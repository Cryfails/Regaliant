//! The game entry points for the native host. Replay owns its own host.

use super::super::resource::{DeviceProfile, NativeDevice, NativeOutput, StoreIdentity};
use super::super::savedstore::SavedStore;
use super::RuntimeHost;
use crate::loader::LoadedModule;
use parking_lot::{Mutex, RwLock};
use std::sync::{Arc, OnceLock};

type GameHost = RuntimeHost<dyn NativeDevice + Send, dyn NativeOutput + Send>;
type SelectServices =
    fn(
        headless: bool,
    ) -> Result<(Box<dyn NativeDevice + Send>, Box<dyn NativeOutput + Send>), &'static str>;
type OpenStore = fn(
    &LoadedModule,
    &DeviceProfile,
    StoreIdentity,
) -> Result<(StoreIdentity, Arc<SavedStore>), &'static str>;

/// The combined runtime supplies T's device and U's output. The opener checks
/// the recorded identity before loading the same store. It returns that identity
/// and the loaded store. The executable has been relocated and finalized.
pub(crate) struct GameServices {
    /// Select the physical adapter and probe U's output needs on that same
    /// adapter. The logical device is created later by `NativeDevice::start`.
    pub select: SelectServices,
    pub open_store: OpenStore,
    /// Stop and join present and completion workers without releasing Vulkan objects.
    pub join_service_workers: fn() -> Result<(), &'static str>,
}

static SERVICES: OnceLock<GameServices> = OnceLock::new();

enum Session {
    Idle,
    Running(Mutex<GameHost>),
    Closing(Option<Arc<SavedStore>>),
    Closed,
}

static SESSION: RwLock<Session> = RwLock::new(Session::Idle);

#[allow(dead_code)] // Called by the combined runtime after the concrete services land.
pub(crate) fn install(services: GameServices) -> Result<(), &'static str> {
    SERVICES
        .set(services)
        .map_err(|_| "native_host_services_already_installed")
}

pub(crate) fn start_game(headless: bool, eboot: &LoadedModule) -> Result<(), &'static str> {
    let services = SERVICES.get().ok_or("native_host_services_unavailable")?;
    let mut session = SESSION.write();
    if !matches!(*session, Session::Idle) {
        return Err("native_host_already_started");
    }
    let (device, output) = (services.select)(headless)?;
    let host = RuntimeHost::start(device, output, |profile, expected| {
        let (stored, store) = (services.open_store)(eboot, profile, expected)?;
        require_store(expected, stored)?;
        Ok(Some(store))
    })?;
    *session = Session::Running(Mutex::new(host));
    Ok(())
}

pub(super) fn require_store(
    expected: StoreIdentity,
    stored: StoreIdentity,
) -> Result<(), &'static str> {
    if expected == stored {
        Ok(())
    } else {
        Err("store_device_identity_mismatch")
    }
}

pub(crate) fn game_running() -> bool {
    matches!(*SESSION.read(), Session::Running(_))
}

#[allow(dead_code)] // The combined reader installs consumers from this store.
pub(crate) fn prepared_store() -> Result<Arc<SavedStore>, &'static str> {
    let session = SESSION.read();
    let store = match &*session {
        Session::Running(host) => host.lock().store.clone(),
        // Readers admitted just before closure may still be starting.
        Session::Closing(store) => store.clone(),
        Session::Idle | Session::Closed => return Err("runtime_host_unavailable"),
    };
    store.ok_or("native_host_store_unavailable")
}

/// Hold the shared admission guard across registration and enqueue. Closing
/// waits for those calls to leave before it wakes and joins the readers.
pub(in crate::gpu) fn admit(submit: impl FnOnce()) {
    if !super::super::live::game_host() {
        submit();
        return;
    }
    admit_to(&SESSION, submit).unwrap_or_else(|reason| super::super::boot::stop_boot(reason));
}

fn admit_to(session: &RwLock<Session>, submit: impl FnOnce()) -> Result<(), &'static str> {
    let session = session.read();
    match *session {
        Session::Idle => Err("runtime_host_unavailable"),
        Session::Running(_) => {
            submit();
            Ok(())
        }
        Session::Closing(_) | Session::Closed => Ok(()),
    }
}

pub(crate) fn shutdown_game() -> Result<(), &'static str> {
    let host = {
        let mut session = SESSION.write();
        let Session::Running(host) = &mut *session else {
            return Ok(());
        };
        let store = host.get_mut().store.clone();
        let Session::Running(host) = std::mem::replace(&mut *session, Session::Closing(store))
        else {
            unreachable!("the host is locked for the transition to closing");
        };
        host.into_inner()
    };
    let services = SERVICES
        .get()
        .expect("a running host has registered services");
    let joined = crate::gpu::stop_native_readers().and_then(|()| (services.join_service_workers)());
    *SESSION.write() = Session::Closed;
    if let Err(reason) = joined {
        return host.keep_for_process_exit(reason);
    }
    host.stop()?;
    super::super::present_validation::finish();
    Ok(())
}

#[cfg(test)]
#[test]
fn runtime_host_rejects_intake_before_boot_and_closes_it_before_teardown() {
    let session = RwLock::new(Session::Idle);
    assert_eq!(
        admit_to(&session, || panic!("queue started before the host")),
        Err("runtime_host_unavailable")
    );
    *session.write() = Session::Closed;
    assert_eq!(
        admit_to(&session, || panic!("queue started during teardown")),
        Ok(())
    );
}
