//! N selects this host before queue registration. Only an explicitly
//! selected reference boot may run the old services. On failure unwind
//! acquired services in reverse order, never fall back to another renderer.

use super::{DeviceNeeds, DeviceProfile, StoreIdentity};
use rdna::{
    analysis::Plan,
    translate::{Output, Spec, fmtplan::FormatPlan},
};
use std::sync::Arc;

/// The same native device request goes to preparation and execution.
/// T selects an enabled profile before K/S prepare or open a store.
pub(crate) trait NativeDevice {
    fn start(&mut self, needs: &DeviceNeeds) -> Result<Arc<DeviceProfile>, &'static str>;
    fn drain(&mut self) -> Result<(), &'static str>;
    fn shutdown(&mut self) -> Result<(), &'static str>;
}

/// U supplies requirements without loading helper-side enhancement
/// machinery. Preserve arbitrary display timing and uncapped rendering.
pub(crate) trait NativeOutput {
    fn needs(&self) -> Result<DeviceNeeds, &'static str>;
    fn start(&mut self, profile: &DeviceProfile) -> Result<(), &'static str>;
    fn shutdown(&mut self) -> Result<(), &'static str>;
}

/// N owns both services for the session. Start T, verify store identity,
/// start U, then admit queues. Stop intake and join workers before T
/// drains. Release U before destroying T. Shutdown consumes the host.
pub(crate) trait NativeHost: Sized {
    fn startup(device: Box<dyn NativeDevice>, output: Box<dyn NativeOutput>) -> Result<Self, &'static str>;
    fn profile(&self) -> &DeviceProfile;
    fn shutdown(self) -> Result<(), &'static str>;
}

/// K/S share immutable prepared output by Arc. No process-memory reads,
/// old specification builder, written-bit state or lazy compilation.
/// Cache by exact program, specialization and device, never hash alone.
pub(crate) struct PreparedShader {
    pub device: StoreIdentity,
    pub key: u64,
    pub plan: Arc<Plan>,
    pub spec: Spec,
    pub out: Output,
    pub atomic_res: Arc<[usize]>,
    pub lod_feed_at: Option<u32>,
    pub agnostic: Arc<[usize]>,
    pub fmt: Arc<FormatPlan>,
}

pub(crate) trait ShaderPreparation {
    /// S consumes K's exact decoded program and interface during preparation.
    /// Refuse unknown instructions and any unapproved numeric relaxation.
    fn prepare(
        &self,
        profile: &DeviceProfile,
        program: &[rdna::Inst],
        plan: Arc<Plan>,
        spec: Spec,
    ) -> Result<Arc<PreparedShader>, &'static str>;
}

/// L owns real input, P may disable only the observation half of a hook.
/// Synchronous game mutations stay synchronous. Submit each span once.
/// In particular a returned payload pointer is no evidence of a write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HleCallback {
    Game(GameInput),
    Observer(Observation),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GameInput {
    // agcdriver submit and submit-multiple, preserving queue and span order.
    SubmitDcb,
    SubmitAcb,
    RegisterOwner,
    RegisterResource,
    // agc and agc_cmd. Keep relocation, generation and the shader registry.
    AllocateOrGrowCommandBuffer,
    EmitPacket,
    EditPacket,
    ExposePayload,
    DefaultRegisters,
    InterpolationMapping,
    PrimitiveState,
    CreateAndRegisterShader,
    // mem, track and the production half of note_port_write and tex_chunk_hook.
    MappingOrProtectionChanged,
    Decommit,
    PortWrite,
    TextureChunkCompleted,
    // engine and cullread.
    ReadbackWait,
    DepthReadWait,
    MaskReadWait,
    // videoout, effects and raise_eop.
    DisplayAttributes,
    RegisterOrChangeBuffers,
    UnregisterBuffers,
    SubmitFlip,
    ReserveFlip,
    CommitFlip,
    FlipStatus,
    EndOfPipeInterrupt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Observation {
    SubmitWitness,
    ResourceRegistrationRow,
    CommandBufferInitWitness,
    AllocationWitness,
    PacketEmissionWitness,
    PacketEditWitness,
    ExposedPayloadWitness,
    ShaderInsertRow,
    LifetimeRow,
    WriteWatchProbe,
    TextureChunkObservation,
    ReadbackObservation,
    CullReadObservation,
    CpuFlipCensus,
}

/// M reports the original name and class. V requires exhaustive explicit
/// inventory. An absent classification is an error. No class grants a
/// substitute producer or makes an unverified alternative successful.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RefusalClass {
    MissingData,
    NeedsNativeAlternative(AlternativeReason),
    DiagnosticOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AlternativeReason {
    Semantics,
    DeviceCapability,
    Conversion,
    Capacity,
}

pub(crate) trait RefusalInventory {
    fn classify(&self, name: &str) -> Result<RefusalClass, &'static str>;
}
