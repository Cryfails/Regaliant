use super::super::{direct::store_client, readers::PacketHeader};
use super::route::ExtraRefusal;

/// Copied with the run. A store handle alone never proves a stage's slot map.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum Seal {
    #[default]
    Unsealed,
    Missing,
    WaysFull,
    Handle(u16),
}

pub(in crate::gpu::native_pass) fn seal(vs: Option<PacketHeader>, pixel_absent: bool) -> Seal {
    let Some(vs) = vs else {
        return Seal::Missing;
    };
    // C2-S needs the same member's checked early/colour inputs for a PS key.
    // Packet headers alone carry none of those witnesses.
    if !vs.complete || !pixel_absent {
        return Seal::Unsealed;
    }
    match store_client::resolve(vs, None, None, None, None) {
        store_client::Resolved::Handle(handle) => Seal::Handle(handle),
        store_client::Resolved::Miss => Seal::Missing,
        // A header that no longer matches its registration is an unsealed id,
        // as it was before the store side named it.
        store_client::Resolved::HeaderChanged => Seal::Unsealed,
        store_client::Resolved::WaysFull => Seal::WaysFull,
        store_client::Resolved::Unformed(_) => Seal::Unsealed,
    }
}

pub(in crate::gpu::native_pass) fn refuse(seal: Seal) -> ExtraRefusal {
    match seal {
        Seal::Missing => ExtraRefusal::StoreMissing,
        Seal::WaysFull => ExtraRefusal::PairWaysFull,
        Seal::Unsealed => ExtraRefusal::StoreUnsealed,
        Seal::Handle(handle) => plan_refusal(store_client::resource_facts(handle).is_some()),
    }
}

fn plan_refusal(facts_present: bool) -> ExtraRefusal {
    // StageResourceFacts is only the code hash and write bits in translator
    // order. It supplies no ResourceLocation, binding or SGPR-read plan.
    if facts_present {
        ExtraRefusal::PlanUnsealed
    } else {
        ExtraRefusal::PlanMissing
    }
}

#[cfg(test)]
#[test]
fn rres_w2_missing_or_unsealed_ids_and_plans_refuse() {
    assert_eq!(refuse(seal(None, true)), ExtraRefusal::StoreMissing);
    assert_eq!(refuse(Seal::Unsealed), ExtraRefusal::StoreUnsealed);
    assert_eq!(refuse(Seal::WaysFull), ExtraRefusal::PairWaysFull);
    assert_eq!(plan_refusal(false), ExtraRefusal::PlanMissing);
    assert_eq!(plan_refusal(true), ExtraRefusal::PlanUnsealed);
}
