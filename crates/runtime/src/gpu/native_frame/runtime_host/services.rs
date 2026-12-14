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

/// The combined runtime supplies T's device and U's native upscaler service.
/// The opener checks the recorded identity before loading the same store. It
/// returns that identity and the loaded store. The executable is finalized.
pub(crate) struct GameServices {
    /// Select the physical adapter and probe U's output needs on that same
    /// adapter. The logical device is created later by `NativeDevice::start`.
    /// `NativeOutput::start` registers SDK availability against that device.
    /// It leaves inactive SDKs without contexts and leaves the service stopped
    /// on error. `shutdown` ends SDK use and retires SDK work by completion.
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
    let (device, upscaler) = (services.select)(headless)?;
    let host = RuntimeHost::start(device, upscaler, |profile, expected| {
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
    stop_game_host(host)
}

fn stop_game_host(mut host: GameHost) -> Result<(), &'static str> {
    // The readers and service workers have joined. Retire the SDK service while
    // its device and the prepared store are still alive.
    if let Err(reason) = host.output.shutdown().and_then(|()| host.device.drain()) {
        return host.keep_for_process_exit(reason);
    }
    drop(host.store.take());
    host.device.shutdown()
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{
        native_frame::resource::{BindingBackend, DeviceNeeds, ShaderBackend},
        offer::{Offer, Report},
        offer_modes::Modes,
    };

    #[derive(Clone, Default)]
    struct Trace {
        calls: Arc<Mutex<Vec<&'static str>>>,
        fail: Option<&'static str>,
    }

    impl Trace {
        fn call(&self, name: &'static str) -> Result<(), &'static str> {
            self.calls.lock().push(name);
            if self.fail == Some(name) {
                return Err(name);
            }
            Ok(())
        }

        fn start_host(&self) -> GameHost {
            RuntimeHost::start(
                Box::new(self.clone()) as Box<dyn NativeDevice + Send>,
                Box::new(self.clone()) as Box<dyn NativeOutput + Send>,
                |_, _| {
                    self.call("verify_store")?;
                    Ok(None)
                },
            )
            .unwrap()
        }
    }

    impl NativeDevice for Trace {
        fn start(&mut self, needs: &DeviceNeeds) -> Result<Arc<DeviceProfile>, &'static str> {
            self.call("device_start")?;
            Ok(Arc::new(DeviceProfile {
                offer: Offer::from_report(Report::default()),
                modes: Modes::NONE,
                enabled: Arc::from([1]),
                upscaler: needs.clone(),
                shaders: ShaderBackend::Pipelines,
                bindings: BindingBackend::Sets,
            }))
        }

        fn drain(&mut self) -> Result<(), &'static str> {
            self.call("device_drain")
        }

        fn shutdown(&mut self) -> Result<(), &'static str> {
            self.call("device_shutdown")
        }
    }

    impl NativeOutput for Trace {
        fn needs(&self) -> Result<DeviceNeeds, &'static str> {
            self.call("sdk_needs")?;
            Ok(DeviceNeeds::default())
        }

        fn start(&mut self, _: &DeviceProfile) -> Result<(), &'static str> {
            self.call("sdk_start")
        }

        fn shutdown(&mut self) -> Result<(), &'static str> {
            self.call("sdk_shutdown")
        }
    }

    #[test]
    fn runtime_host_sdk_starts_after_device_and_stops_before_drain() {
        let trace = Trace::default();
        stop_game_host(trace.start_host()).unwrap();
        assert_eq!(
            *trace.calls.lock(),
            [
                "sdk_needs",
                "device_start",
                "verify_store",
                "sdk_start",
                "sdk_shutdown",
                "device_drain",
                "device_shutdown",
            ]
        );
    }

    #[test]
    fn runtime_host_sdk_failed_shutdown_keeps_device_alive() {
        let trace = Trace {
            fail: Some("sdk_shutdown"),
            ..Trace::default()
        };
        assert_eq!(stop_game_host(trace.start_host()), Err("sdk_shutdown"));
        assert_eq!(
            *trace.calls.lock(),
            [
                "sdk_needs",
                "device_start",
                "verify_store",
                "sdk_start",
                "sdk_shutdown"
            ]
        );
        assert_eq!(Arc::strong_count(&trace.calls), 3);
    }
}
