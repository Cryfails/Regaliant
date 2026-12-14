//! Offline acceptance of native alternatives. A planned conversion, a
//! successful command recording, or a named diagnostic cannot prove output.

use super::{
    images::format_table::{self, Block},
    resource::{
        AlternativeReason, Backing, Content, ImageLayout, Operation, Phase, Producer, RefusalClass,
        RefusalInventory, Region, Resource, ResourceVersion, VersionId, checked_end,
    },
};

#[derive(Clone, Copy)]
pub(crate) enum OutputProducer {
    Gpu { operation: Operation, output: u32 },
    Host { event: u64 },
}

/// A reference fixture declares each independently observable output. Image
/// bytes use tightly packed samples of the specified clip in the fixture's
/// readback format. The guest byte span need not equal that packed size.
pub(crate) struct ExpectedOutput<'a> {
    pub producer: OutputProducer,
    pub region: Region,
    pub backing: Backing,
    pub input: Option<VersionId>,
    pub layout: Option<&'a ImageLayout>,
    pub bytes: &'a [u8],
}

/// The readback harness obtains the bytes through the completed version's
/// native output path. A receipt alone supplies no readback bytes.
pub(crate) struct OutputReadback<'a> {
    pub version: &'a ResourceVersion,
    pub bytes: &'a [u8],
}

/// The inventory can be scoped to the originating refusal site when a name
/// spans several mechanisms. Each output needs its own matching readback.
pub(crate) fn verify_alternative(
    inventory: &impl RefusalInventory,
    name: &str,
    expected: &[ExpectedOutput<'_>],
    actual: &[OutputReadback<'_>],
) -> Result<AlternativeReason, &'static str> {
    let RefusalClass::NeedsNativeAlternative(reason) = inventory.classify(name)? else {
        return Err("alternative_not_classified");
    };
    if expected.is_empty() || expected.len() != actual.len() {
        return Err("alternative_output_missing");
    }
    let mut versions = std::collections::HashSet::with_capacity(actual.len());
    for (wanted, observed) in expected.iter().zip(actual) {
        if output_len(wanted.region, wanted.layout)? != wanted.bytes.len() {
            return Err("alternative_output_reference_size");
        }
        let version = observed.version;
        if !versions.insert(version.id) {
            return Err("alternative_output_reused");
        }
        if wanted.backing != version.backing
            || wanted.region != version.region
            || wanted.input != version.origin
            || matches!(
                version.content,
                Content::Pending { .. } | Content::Unknown(_)
            )
        {
            return Err("alternative_output_wrong_version");
        }
        match (wanted.producer, &version.producer) {
            (
                OutputProducer::Gpu { operation, output },
                Producer::Gpu {
                    write,
                    phase: Phase::Completed,
                },
            ) if operation.batch.value != 0
                && write.declaration().op == operation
                && write.declaration().output == output => {}
            (OutputProducer::Host { event }, Producer::Host { event: observed })
                if event != 0
                    && event == *observed
                    && version.region.resource == Resource::Host
                    && version.content == Content::Plain => {}
            (
                _,
                Producer::Gpu {
                    phase: Phase::Recorded | Phase::Submitted,
                    ..
                },
            ) => {
                return Err("alternative_output_incomplete");
            }
            _ => return Err("alternative_output_wrong_producer"),
        }
        compare_readback(wanted.bytes, observed.bytes)?;
    }
    Ok(reason)
}

fn output_len(region: Region, layout: Option<&ImageLayout>) -> Result<usize, &'static str> {
    checked_end(region.bytes)?;
    let invalid = "alternative_output_geometry";
    let Resource::Image { surface, span, .. } = region.resource else {
        if layout.is_some()
            || region.rect.is_some()
            || region.z.is_some()
            || region.samples.is_some()
        {
            return Err(invalid);
        }
        return usize::try_from(region.bytes.len).map_err(|_| invalid);
    };

    let layout = layout.ok_or(invalid)?;
    if surface.format != layout.format
        || surface.aspect != layout.aspect
        || span.lo != span.hi
        || span.count == 0
        || span
            .first
            .checked_add(span.count)
            .is_none_or(|end| end > layout.layers)
        || !(1..=64).contains(&layout.samples)
    {
        return Err(invalid);
    }
    let extent = |dimension: u32| {
        dimension
            .checked_shr(span.lo)
            .filter(|_| dimension != 0)
            .map(|n| n.max(1))
            .ok_or(invalid)
    };
    let (width, height, depth) = (
        extent(layout.extent.width)?,
        extent(layout.extent.height)?,
        extent(layout.extent.depth)?,
    );
    let (x0, y0, x1, y1) = region.rect.unwrap_or((0, 0, width, height));
    let (z0, z1) = region.z.unwrap_or((0, depth));
    let bytes = format_table::aspect_bytes(layout.format, layout.aspect).ok_or(invalid)?;
    let block = format_table::color(layout.format).map_or(
        Block {
            width: 1,
            height: 1,
            bytes,
        },
        |format| format.block,
    );
    let sample_bits = u64::MAX >> (64 - layout.samples);
    let samples = region.samples.unwrap_or(sample_bits);
    if x0 >= x1
        || x1 > width
        || y0 >= y1
        || y1 > height
        || z0 >= z1
        || z1 > depth
        || samples == 0
        || samples & !sample_bits != 0
        || x0 % block.width != 0
        || (x1 != width && x1 % block.width != 0)
        || y0 % block.height != 0
        || (y1 != height && y1 % block.height != 0)
    {
        return Err(invalid);
    }
    let bytes = block.area_bytes(x1 - x0, y1 - y0).ok_or(invalid)?;
    [z1 - z0, span.count, samples.count_ones()]
        .into_iter()
        .try_fold(bytes, |size, count| {
            size.checked_mul(u64::from(count)).ok_or(invalid)
        })
        .and_then(|size| usize::try_from(size).map_err(|_| invalid))
}

fn compare_readback(expected: &[u8], actual: &[u8]) -> Result<(), &'static str> {
    if expected.is_empty() || actual.len() != expected.len() {
        return Err("alternative_output_missing");
    }
    if actual != expected {
        return Err("alternative_output_mismatch");
    }
    Ok(())
}

#[test]
fn native_v_alternative_requires_a_classification_and_nonempty_evidence() {
    use super::native_boundary_tests::Inventory;

    assert_eq!(
        verify_alternative(&Inventory, "texture_dcc", &[], &[]),
        Err("alternative_output_missing")
    );
    assert_eq!(
        verify_alternative(&Inventory, "saved_guest_range_unproven", &[], &[]),
        Err("alternative_not_classified")
    );
    assert_eq!(
        verify_alternative(&Inventory, "new_unclassified_refusal", &[], &[]),
        Err("refusal_classification_unknown")
    );
}

#[test]
fn native_v_alternative_comparison_checks_every_byte() {
    let expected = [0x12, 0x34, 0x56, 0x78];
    assert_eq!(compare_readback(&expected, &expected.to_vec()), Ok(()));
    assert_eq!(
        compare_readback(&[], &[]),
        Err("alternative_output_missing")
    );
    assert_eq!(
        compare_readback(&expected, &expected[..3]),
        Err("alternative_output_missing")
    );
    let mut mismatched = expected;
    mismatched[3] = 0;
    assert_eq!(
        compare_readback(&expected, &mismatched),
        Err("alternative_output_mismatch")
    );
}

#[test]
fn native_v_alternative_host_readback_requires_the_full_current_output() {
    use super::{
        compute::GuestRange, issue::seam::RangeMark, native_boundary_tests::Inventory,
        resource::Storage,
    };

    // Exercise the verifier with a host receipt fixture. Acceptance of an
    // engine alternative must obtain its receipt and bytes from that path.
    let region = Region {
        resource: Resource::Host,
        bytes: GuestRange { base: 64, len: 4 },
        rect: None,
        z: None,
        samples: None,
    };
    let backing = Backing {
        allocation: 2,
        storage: Storage::Owned {
            bytes: region.bytes,
            offset: 0,
            lifetime: 1,
        },
        mark: RangeMark {
            touched: 0,
            image: 0,
            cp: 0,
            map: 1,
            copies: 0,
        },
        watch: 1,
    };
    let mut version = ResourceVersion {
        id: VersionId(1),
        region,
        backing,
        producer: Producer::Host { event: 2 },
        content: Content::Plain,
        origin: None,
    };
    let reference = [0x12, 0x34, 0x56, 0x78];
    let mut expected = ExpectedOutput {
        producer: OutputProducer::Host { event: 2 },
        region,
        backing,
        input: None,
        layout: None,
        bytes: &reference,
    };
    let actual = u32::to_le_bytes(0x7856_3412);
    let verify = |reference: &ExpectedOutput<'_>, version: &ResourceVersion, bytes: &[u8]| {
        verify_alternative(
            &Inventory,
            "resource_new_lifetime_required",
            std::slice::from_ref(reference),
            &[OutputReadback { version, bytes }],
        )
    };
    assert_eq!(
        verify(&expected, &version, &actual),
        Ok(AlternativeReason::Conversion)
    );
    assert_eq!(
        verify(&expected, &version, &actual[..3]),
        Err("alternative_output_missing")
    );
    version.producer = Producer::Host { event: 3 };
    assert_eq!(
        verify(&expected, &version, &actual),
        Err("alternative_output_wrong_producer")
    );
    expected.bytes = &reference[..3];
    assert_eq!(
        verify(&expected, &version, &actual[..3]),
        Err("alternative_output_reference_size")
    );
}
