//! Native session lifetime. The selected device and output services belong to
//! the same session and share the exact enabled device profile.

use super::resource::{DeviceProfile, NativeDevice, NativeHost, NativeOutput, StoreIdentity};
use super::savedstore::SavedStore;
use std::sync::Arc;

pub(crate) mod services;

pub(crate) struct RuntimeHost<
    D: NativeDevice + ?Sized = dyn NativeDevice,
    O: NativeOutput + ?Sized = dyn NativeOutput,
> {
    device: Box<D>,
    output: Box<O>,
    profile: Arc<DeviceProfile>,
    store: Option<Arc<SavedStore>>,
}

impl<D: NativeDevice + ?Sized, O: NativeOutput + ?Sized> RuntimeHost<D, O> {
    fn start(
        mut device: Box<D>,
        output: Box<O>,
        open_store: impl FnOnce(
            &DeviceProfile,
            StoreIdentity,
        ) -> Result<Option<Arc<SavedStore>>, &'static str>,
    ) -> Result<Self, &'static str> {
        let needs = output.needs()?;
        let profile = device.start(&needs)?;
        let store = match profile
            .identity()
            .and_then(|identity| open_store(&profile, identity))
        {
            Ok(store) => store,
            Err(reason) => {
                rollback("device", device.shutdown());
                return Err(reason);
            }
        };
        let mut host = Self {
            device,
            output,
            profile,
            store,
        };
        if let Err(reason) = host.output.start(&host.profile) {
            rollback("startup", host.stop());
            return Err(reason);
        }
        Ok(host)
    }

    fn stop(mut self) -> Result<(), &'static str> {
        if let Err(reason) = self.device.drain().and_then(|()| self.output.shutdown()) {
            return self.keep_for_process_exit(reason);
        }
        drop(self.store.take());
        self.device.shutdown()
    }

    fn keep_for_process_exit(self, reason: &'static str) -> Result<(), &'static str> {
        // Users of the Vulkan objects may still be alive. Dropping either
        // service here could destroy those objects before process exit.
        std::mem::forget(self);
        Err(reason)
    }
}

fn rollback(service: &str, result: Result<(), &'static str>) {
    if let Err(reason) = result {
        crate::error!("native_boot: {service} rollback failed ({reason})");
    }
}

impl NativeHost for RuntimeHost {
    fn startup(
        device: Box<dyn NativeDevice>,
        output: Box<dyn NativeOutput>,
    ) -> Result<Self, &'static str> {
        // The standalone contract starts services without an opened store. The
        // game entry point additionally verifies the actual store before output.
        Self::start(device, output, |_, _| Ok(None))
    }

    fn profile(&self) -> &DeviceProfile {
        &self.profile
    }

    fn shutdown(self) -> Result<(), &'static str> {
        self.stop()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{
        native_frame::resource::{BindingBackend, DeviceNeeds, ShaderBackend},
        offer::{Offer, Report},
        offer_modes::Modes,
    };
    use std::{cell::RefCell, rc::Rc};

    #[derive(Clone)]
    struct Trace {
        calls: Rc<RefCell<Vec<&'static str>>>,
        fail: Option<&'static str>,
    }

    impl Trace {
        fn call(&self, name: &'static str) -> Result<(), &'static str> {
            self.calls.borrow_mut().push(name);
            if self.fail == Some(name) {
                Err(name)
            } else {
                Ok(())
            }
        }
    }

    struct Device(Trace);
    struct Output(Trace);

    impl NativeDevice for Device {
        fn start(&mut self, needs: &DeviceNeeds) -> Result<Arc<DeviceProfile>, &'static str> {
            self.0.call("device_start")?;
            assert_eq!(needs.features, ["timelineSemaphore"]);
            let enabled = if self.0.fail == Some("store_device_features_unreadable") {
                &[][..]
            } else {
                &[1][..]
            };
            Ok(Arc::new(DeviceProfile {
                offer: Offer::from_report(Report::default()),
                modes: Modes::NONE,
                enabled: Arc::from(enabled),
                upscaler: needs.clone(),
                shaders: ShaderBackend::Pipelines,
                bindings: BindingBackend::Sets,
            }))
        }

        fn drain(&mut self) -> Result<(), &'static str> {
            self.0.call("device_drain")
        }

        fn shutdown(&mut self) -> Result<(), &'static str> {
            self.0.call("device_shutdown")
        }
    }

    impl NativeOutput for Output {
        fn needs(&self) -> Result<DeviceNeeds, &'static str> {
            self.0.call("output_needs")?;
            Ok(DeviceNeeds {
                features: vec!["timelineSemaphore".into()],
                ..DeviceNeeds::default()
            })
        }

        fn start(&mut self, profile: &DeviceProfile) -> Result<(), &'static str> {
            assert_eq!(profile.upscaler.features, ["timelineSemaphore"]);
            self.0.call("output_start")
        }

        fn shutdown(&mut self) -> Result<(), &'static str> {
            self.0.call("output_shutdown")
        }
    }

    fn trace(fail: Option<&'static str>) -> Trace {
        Trace {
            calls: Rc::default(),
            fail,
        }
    }

    #[test]
    fn runtime_host_contract_uses_the_actual_profile_and_releases_in_order() {
        let trace = trace(None);
        let host = RuntimeHost::startup(
            Box::new(Device(trace.clone())),
            Box::new(Output(trace.clone())),
        )
        .unwrap();
        assert_eq!(host.profile().bindings, BindingBackend::Sets);
        host.shutdown().unwrap();
        assert_eq!(
            *trace.calls.borrow(),
            [
                "output_needs",
                "device_start",
                "output_start",
                "device_drain",
                "output_shutdown",
                "device_shutdown"
            ]
        );
    }

    #[test]
    fn runtime_host_startup_refusals_stop_before_queue_admission_and_unwind() {
        let cases: &[(&str, &[&str])] = &[
            ("output_needs", &["output_needs"]),
            ("device_start", &["output_needs", "device_start"]),
            (
                "store_device_features_unreadable",
                &["output_needs", "device_start", "device_shutdown"],
            ),
            (
                "store_device_identity_mismatch",
                &[
                    "output_needs",
                    "device_start",
                    "store_check",
                    "device_shutdown",
                ],
            ),
            (
                "output_start",
                &[
                    "output_needs",
                    "device_start",
                    "store_check",
                    "output_start",
                    "device_drain",
                    "output_shutdown",
                    "device_shutdown",
                ],
            ),
        ];
        for &(failure, expected) in cases {
            let trace = trace(Some(failure));
            let result = RuntimeHost::start(
                Box::new(Device(trace.clone())),
                Box::new(Output(trace.clone())),
                |_, identity| {
                    let mut stored = identity;
                    if failure == "store_device_identity_mismatch" {
                        stored.modes ^= 1;
                    }
                    trace.calls.borrow_mut().push("store_check");
                    services::require_store(identity, stored).map(|()| None)
                },
            );
            assert_eq!(result.err(), Some(failure));
            assert_eq!(*trace.calls.borrow(), expected);
        }
    }

    #[test]
    fn runtime_host_failed_drain_keeps_dependent_services_alive() {
        let trace = trace(Some("device_drain"));
        let host = RuntimeHost::startup(
            Box::new(Device(trace.clone())),
            Box::new(Output(trace.clone())),
        )
        .unwrap();
        assert_eq!(host.shutdown(), Err("device_drain"));
        assert_eq!(
            Rc::strong_count(&trace.calls),
            3,
            "the device and output stay alive"
        );
        assert_eq!(
            *trace.calls.borrow(),
            [
                "output_needs",
                "device_start",
                "output_start",
                "device_drain"
            ]
        );
    }
}
