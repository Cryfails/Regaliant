use super::*;
use rdna::seal::{Input, Occurrence, On, Provenance, Run, WitnessBatch};

/// Input representatives are selected before entry. Launch classes are the
/// zero-axis mask, the zero/nonzero element count and the copy limit boundary.
/// Nonwrapping half-open ranges are either disjoint, partially intersect,
/// contained, or equal. The operand order includes both sides for every
/// asymmetric relation. The base comparison has all three order relations.
pub(crate) fn copy_operands() -> (WitnessBatch, Vec<Input>) {
    let mut batch = WitnessBatch::default();
    let mut expected = Vec::new();
    let mut input = |row: RowKey<'static>, class, kind| {
        let input = Input {
            row,
            scenario: "copy-operands",
            class,
            occurrence: Occurrence { command: expected.len() as u64 + 1, version: 0, generation: 0 },
            run: Run::Fixture,
            provenance: match kind {
                "V" => Provenance::Varied {
                    domain: row.check, representative: class, preserved: row.prerequisite,
                },
                "P" => Provenance::Premise {
                    missing: if row == COPY_AFFINE_STORE { "admissible lowered store address operands" }
                        else { "availability of command-entry descriptor words" },
                    preserved: row.prerequisite,
                },
                "E" => Provenance::Exact { facts: row.prerequisite },
                _ => unreachable!(),
            },
            device_offer: 0,
            specialization: "native copy address proof",
        };
        expected.push(input.clone());
        input
    };

    fn range(base: u64, len: u64) -> GuestRange {
        GuestRange { base, len }
    }

    for (class, accepted, whole ) in [
        ("whole", true, true),
        ("partial", false, false),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_WHOLE_GROUPS, class, "E"));
        let expected_result = if accepted { Ok(()) } else { Err(why::LAUNCH) };
        assert_eq!(whole_groups_with(whole, &mut evaluation), expected_result);
        assert_eq!(whole_groups_with(whole, &mut Evaluation::off()), expected_result);
    }

    for (class, accepted, groups ) in [
        ("zero_axes_7", false, [0, 0, 0]),
        ("zero_axes_3", false, [0, 0, 1]),
        ("zero_axes_5", false, [0, 1, 0]),
        ("zero_axes_1", false, [0, 1, 1]),
        ("zero_axes_6", false, [1, 0, 0]),
        ("zero_axes_2", false, [1, 0, 1]),
        ("zero_axes_4", false, [1, 1, 0]),
        ("nonzero", true, [1, 1, 1]),
        ("nonzero", true, [u32::MAX; 3]),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_LANES, class, "V"));
        let expected_result = if accepted { Ok(()) } else { Err(why::EMPTY) };
        assert_eq!(lanes_with(groups, &mut evaluation), expected_result);
        assert_eq!(lanes_with(groups, &mut Evaluation::off()), expected_result);
    }

    for (class, accepted, count ) in [
        ("empty", false, 0),
        ("nonempty", true, 1),
        ("nonempty", true, u64::MAX),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_ELEMENTS, class, "V"));
        let expected_result = if accepted { Ok(()) } else { Err(why::EMPTY) };
        assert_eq!(elements_with(count, &mut evaluation), expected_result);
        assert_eq!(elements_with(count, &mut Evaluation::off()), expected_result);
    }

    for (class, accepted, bytes ) in [
        ("under_limit", true, FORWARD_BYTES_MAX - 1),
        ("at_limit", true, FORWARD_BYTES_MAX),
        ("over_limit", false, FORWARD_BYTES_MAX + 1),
        ("over_limit", false, u64::MAX),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_LIMIT, class, "V"));
        let expected_result = if accepted { Ok(()) } else { Err(why::TOO_LARGE) };
        assert_eq!(limit_with(bytes, &mut evaluation), expected_result);
        assert_eq!(limit_with(bytes, &mut Evaluation::off()), expected_result);
    }

    for (class, accepted, dst, src ) in [
        ("disjoint", true, range(0, 4), range(4, 4)),
        ("disjoint", true, range(4, 4), range(0, 4)),
        ("disjoint", true, range(0, 4), range(8, 4)),
        ("disjoint", true, range(8, 4), range(0, 4)),
        ("partial_alias", false, range(0, 8), range(4, 8)),
        ("partial_alias", false, range(4, 8), range(0, 8)),
        ("same", false, range(4, 4), range(4, 4)),
        ("contained", false, range(4, 8), range(8, 4)),
        ("contained", false, range(8, 4), range(4, 8)),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_OVERLAP, class, "V"));
        let expected_result = if accepted { Ok(()) } else { Err(why::OVERLAP) };
        assert_eq!(overlap_with(dst, src, &mut evaluation), expected_result);
        assert_eq!(overlap_with(dst, src, &mut Evaluation::off()), expected_result);
    }

    for (class, accepted, base, address ) in [
        ("before", false, 1, 0),
        ("at_base", true, u64::MAX, u64::MAX),
        ("above", true, 0, u64::MAX),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_STORE_DESCRIPTOR_BASE, class, "E"));
        let expected_result = if accepted { Ok(()) } else { Err(why::STORE_RANGE) };
        assert_eq!(store_descriptor_base_with(base, address, &mut evaluation), expected_result);
        assert_eq!(store_descriptor_base_with(base, address, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, bound, inclusive) in [
        ("exclusive_zero", Ok(0), 0, false),
        ("exclusive_max", Ok(u64::MAX), u64::MAX, false),
        ("inclusive", Ok(1), 0, true),
        ("inclusive", Ok(u64::MAX), u64::MAX - 1, true),
        ("inclusive_wrap", Err(why::WRAP), u64::MAX, true),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_GUARD_BOUND_END, class, "E"));
        assert_eq!(guard_bound_end_with(bound, inclusive, &mut evaluation), expected_result);
        assert_eq!(guard_bound_end_with(bound, inclusive, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, axis, difference) in [
        ("equal", Ok(()), 0, 0),
        ("axis_0", Err(why::STORES_DIFFER), 0, 4),
        ("axis_1", Err(why::STORES_DIFFER), 1, 4),
        ("axis_2", Err(why::STORES_DIFFER), 2, 4),
        ("axis_3", Err(why::STORES_DIFFER), 3, 4),
        ("axis_4", Err(why::STORES_DIFFER), 4, 4),
        ("axis_5", Err(why::STORES_DIFFER), 5, 4),
    ] {
        let mut terms = [0; 6];
        terms[axis] = difference;
        let (terms, first) = (&terms, &[0; 6]);
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_STORE_AGREE, class, "V"));
        assert_eq!(store_agree_with(terms, first, &mut evaluation), expected_result);
        assert_eq!(store_agree_with(terms, first, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, coefficient, step) in [
        ("dense", Ok(()), 4, 4),
        ("coefficient_below", Err(why::STORE_LAYOUT), 4, 8),
        ("coefficient_above", Err(why::STORE_LAYOUT), 8, 4),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_STORE_DENSE_STEP, class, "V"));
        assert_eq!(store_dense_step_with(coefficient, step, &mut evaluation), expected_result);
        assert_eq!(store_dense_step_with(coefficient, step, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, step, extent) in [
        ("extent_fits", Ok(8), 4, 2),
        ("extent_fits", Ok(u64::MAX - 1), u64::MAX / 2, 2),
        ("extent_wrap", Err(why::WRAP), u64::MAX / 2 + 1, 2),
        ("extent_wrap", Err(why::WRAP), 4, u64::MAX),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_STORE_NEXT_STEP, class, "V"));
        assert_eq!(store_next_step_with(step, extent, &mut evaluation), expected_result);
        assert_eq!(store_next_step_with(step, extent, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, highest, bytes, stride) in [
        ("before_stride", Ok(()), 0, 4, 8),
        ("at_stride", Ok(()), 4, 4, 8),
        ("past_stride", Err(why::STORE_RANGE), 5, 4, 8),
        ("short_stride", Err(why::STORE_RANGE), 0, 16, 1),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_STORE_RECORD_END, class, "E"));
        assert_eq!(store_record_end_with(highest, bytes, stride, &mut evaluation), expected_result);
        assert_eq!(store_record_end_with(highest, bytes, stride, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, highest, dwords, stride) in [
        ("before_stride", Ok(()), 0, 1, 8),
        ("at_stride", Ok(()), 4, 1, 8),
        ("past_stride", Err(why::SOURCE_RANGE), 5, 1, 8),
        ("short_stride", Err(why::SOURCE_RANGE), 0, 4, 1),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_SOURCE_RECORD_END, class, "E"));
        assert_eq!(source_record_end_with(highest, dwords, stride, &mut evaluation), expected_result);
        assert_eq!(source_record_end_with(highest, dwords, stride, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, off, dwords, bytes) in [
        ("scalar_before_end", Ok(()), 0, 1, 8),
        ("scalar_at_end", Ok(()), 4, 1, 8),
        ("scalar_past_end", Err(why::CONSTANT_BUFFER), 4, 2, 8),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_SOURCE_SCALAR_EXTENT, class, "E"));
        assert_eq!(source_scalar_extent_with(off, dwords, bytes, &mut evaluation), expected_result);
        assert_eq!(source_scalar_extent_with(off, dwords, bytes, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, highest, dwords, bytes) in [
        ("vector_before_end", Ok(()), 0, 1, 8),
        ("vector_at_end", Ok(()), 4, 1, 8),
        ("vector_past_end", Err(why::SOURCE_RANGE), 5, 1, 8),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_SOURCE_VECTOR_EXTENT, class, "E"));
        assert_eq!(source_vector_extent_with(highest, dwords, bytes, &mut evaluation), expected_result);
        assert_eq!(source_vector_extent_with(highest, dwords, bytes, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, endpoint) in [
        ("zero", Ok(0), 0),
        ("last_address", Ok(u64::MAX), u128::from(u64::MAX)),
        ("above_address_space", Err(why::WRAP), u128::from(u64::MAX) + 1),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_SOURCE_END_WORD, class, "E"));
        assert_eq!(source_end_word_with(endpoint, &mut evaluation), expected_result);
        assert_eq!(source_end_word_with(endpoint, &mut Evaluation::off()), expected_result);
    }

    for (class, expected_result, lo, hi) in [
        ("increasing", Ok(()), 4, 8),
        ("empty", Err(why::EMPTY), 4, 4),
        ("inverted", Err(why::EMPTY), 8, 4),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_NATIVE_SOURCE_NONEMPTY, class, "E"));
        assert_eq!(native_source_nonempty_with(lo, hi, &mut evaluation), expected_result);
        assert_eq!(native_source_nonempty_with(lo, hi, &mut Evaluation::off()), expected_result);
    }

    for (class, want, range, limit) in [
        ("result32_limit", Ok((0, U32)), (0, U32), U32),
        ("result32_wrap", Err(why::WRAP), (0, U32 + 1), U32),
        ("result64_limit", Ok((0, u128::from(u64::MAX))), (0, u128::from(u64::MAX)), u128::from(u64::MAX)),
        ("result64_wrap", Err(why::WRAP), (0, u128::from(u64::MAX) + 1), u128::from(u64::MAX)),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_INTERVAL_BOUND, class, "E"));
        assert_eq!(interval_bound_with(range, limit, &mut evaluation), want);
        assert_eq!(interval_bound_with(range, limit, &mut Evaluation::off()), want);
    }

    for (class, want, lhs, rhs) in [
        ("subtract_positive", Ok((1, 3)), (2, 4), (1, 1)),
        ("subtract_zero", Ok((0, 3)), (2, 4), (1, 2)),
        ("subtract_wrap", Err(why::WRAP), (2, 4), (1, 3)),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_INTERVAL_SUBTRACT, class, "E"));
        assert_eq!(interval_subtract_with(lhs, rhs, &mut evaluation), want);
        assert_eq!(interval_subtract_with(lhs, rhs, &mut Evaluation::off()), want);
    }

    for (class, want, lo, hi) in [
        ("fixed_zero", Ok((0, 0)), 0, 0),
        ("fixed_masked", Ok((32, 32)), 32, 32),
        ("varying", Err(why::SHIFT), 1, 2),
        ("varying", Err(why::SHIFT), 0, U32),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_INTERVAL_SHIFT_COUNT, class, "E"));
        assert_eq!(interval_shift_count_with(lo, hi, &mut evaluation), want);
        assert_eq!(interval_shift_count_with(lo, hi, &mut Evaluation::off()), want);
    }

    for (class, want, a, c) in [
        ("add_inside", Ok(7), 3, 4),
        ("add_boundary", Ok(u64::MAX), u64::MAX - 1, 1),
        ("add_wrap", Err(why::WRAP), u64::MAX, 1),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_UNIFORM_ADD, class, "E"));
        assert_eq!(uniform_add_with(a, c, &mut evaluation), want);
        assert_eq!(uniform_add_with(a, c, &mut Evaluation::off()), want);
    }

    for (class, want, a, c) in [
        ("mul_zero", Ok(0), 0, u64::MAX),
        ("mul_inside", Ok(12), 3, 4),
        ("mul_boundary", Ok(u64::MAX), u64::MAX, 1),
        ("mul_wrap", Err(why::WRAP), u64::MAX, 2),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_UNIFORM_MUL, class, "E"));
        assert_eq!(uniform_mul_with(a, c, &mut evaluation), want);
        assert_eq!(uniform_mul_with(a, c, &mut Evaluation::off()), want);
    }

    for (class, want, d) in [
        ("uniform_zero", Err(why::MODULUS_ZERO), 0),
        ("uniform_positive", Ok(1), 1),
        ("uniform_positive", Ok(u64::MAX), u64::MAX),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_UNIFORM_NONZERO_DIVISOR, class, "E"));
        assert_eq!(uniform_nonzero_divisor_with(d, &mut evaluation), want);
        assert_eq!(uniform_nonzero_divisor_with(d, &mut Evaluation::off()), want);
    }

    for (class, want, inner, size, stride) in [
        ("inside", Ok(()), 0, 4, 8),
        ("at_end", Ok(()), 4, 4, 8),
        ("past_end", Err(why::SOURCE_RANGE), 5, 4, 8),
        ("short_record", Err(why::SOURCE_RANGE), 0, 16, 1),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_UNIFORM_READ_STRIDE, class, "E"));
        assert_eq!(uniform_read_stride_with(inner, size, stride, &mut evaluation), want);
        assert_eq!(uniform_read_stride_with(inner, size, stride, &mut Evaluation::off()), want);
    }

    for (class, want, off, dwords, bytes) in [
        ("scalar_before_end", Ok(()), 0, 1, 8),
        ("scalar_at_end", Ok(()), 4, 1, 8),
        ("scalar_past_end", Err(why::CONSTANT_BUFFER), 5, 1, 8),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_UNIFORM_SCALAR_EXTENT, class, "E"));
        assert_eq!(uniform_scalar_extent_with(off, dwords, bytes, &mut evaluation), want);
        assert_eq!(uniform_scalar_extent_with(off, dwords, bytes, &mut Evaluation::off()), want);
    }

    for (class, want, off, size, bytes) in [
        ("vector_before_end", Ok(()), 0, 4, 8),
        ("vector_at_end", Ok(()), 4, 4, 8),
        ("vector_past_end", Err(why::SOURCE_RANGE), 5, 4, 8),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_UNIFORM_VECTOR_EXTENT, class, "E"));
        assert_eq!(uniform_vector_extent_with(off, size, bytes, &mut evaluation), want);
        assert_eq!(uniform_vector_extent_with(off, size, bytes, &mut Evaluation::off()), want);
    }

    for (class, want, axis, components) in [
        ("axis0_components1", Ok(()), 0, 1),
        ("axis1_components1", Err(why::THREAD_ID), 1, 1),
        ("axis2_components1", Err(why::THREAD_ID), 2, 1),
        ("axis0_components2", Ok(()), 0, 2),
        ("axis1_components2", Ok(()), 1, 2),
        ("axis2_components2", Err(why::THREAD_ID), 2, 2),
        ("axis0_components3", Ok(()), 0, 3),
        ("axis1_components3", Ok(()), 1, 3),
        ("axis2_components3", Ok(()), 2, 3),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_THREAD_AXIS, class, "E"));
        assert_eq!(thread_axis_with(axis, components, &mut evaluation), want);
        assert_eq!(thread_axis_with(axis, components, &mut Evaluation::off()), want);
    }

    for (class, want, sys, sgpr) in [
        ("group_x", Ok(0), [Some(4), None, None], 4),
        ("group_y", Ok(1), [None, Some(4), None], 4),
        ("group_z", Ok(2), [None, None, Some(4)], 4),
        ("group_absent", Err(why::THREAD_ID), [None; 3], 4),
        ("other_sgpr", Err(why::THREAD_ID), [Some(4), Some(5), Some(6)], 7),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_SYSTEM_AXIS, class, "E"));
        assert_eq!(system_axis_with(sys, sgpr, &mut evaluation), want);
        assert_eq!(system_axis_with(sys, sgpr, &mut Evaluation::off()), want);
    }

    // Affine admission preserves the six launch axes; only the lowered
    // expression varies under the source row's missing address premise.
    let zero = [0i128; 6];
    for (class, node, want) in [
        ("zero", Fnd::Const(0), Ok((zero, 0))),
        ("positive", Fnd::Const(16), Ok((zero, 16))),
        ("modulo", Fnd::Mod(0, 1), Err(why::STORE_LAYOUT)),
        ("varying_product", Fnd::Mul64(0, 2), Err(why::STORE_LAYOUT)),
    ] {
        let nodes = [Fnd::Leaf(0), Fnd::Const(3), Fnd::Leaf(1), node];
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_AFFINE_STORE, class, "P"));
        assert_eq!(affine_store_with::<true, _>(&nodes, 3, &mut evaluation), want);
    }

    for (class, pos, state, in_slot, admitted) in [
        ("aligned_vacant", 0, None, true, true), ("occupied", 0, Some((1, 1)), true, false),
        ("remainder1", 1, None, true, false), ("remainder2", 2, None, true, false),
        ("remainder3", 3, None, true, false), ("outside", 16, None, false, false),
    ] {
        let mut slot = state;
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_TILE_VACANCY, class, "V"));
        let result = tile_vacancy_with(in_slot.then_some(&mut slot), pos, &mut evaluation);
        assert_eq!(result.is_ok(), admitted);
        if let Ok(owner) = result { *owner = Some((0, 0)); }
        assert_eq!(slot, if admitted { Some((0, 0)) } else { state });
    }

    let letters = [(0x1000, 0xabcdef01u32)];
    let reader = |at| letters.iter().find(|&&(address, _)| address == at)
        .map(|&(_, word)| word).ok_or("missing_fixture_word");
    for (class, at, want) in [
        ("word_present", 0x1000, Ok(0xabcdef01)), ("word_unread", 0x1004, Err(why::CONSTANT_UNREAD)),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_UNIFORM_WORD, class, "E"));
        assert_eq!(uniform_word_with(&reader, at, &mut evaluation), want);
    }
    for (class, node, want) in [
        ("lowered_zero", Fnd::Const(0), Err(why::MODULUS_ZERO)),
        ("lowered_fixed", Fnd::Const(u64::MAX), Ok(3)),
        ("lowered_varying", Fnd::Leaf(1), Err(why::NOT_UNIFORM)),
    ] {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_LOWERED_DIVISOR, class, "E"));
        assert_eq!(lowered_divisor_with(node, 3, &mut evaluation), want);
    }
    for (oob, records) in (0..4).flat_map(|oob| [0, 8].into_iter().map(move |records| (oob, records))) {
        let (class, want) = if records == 0 || matches!(oob, 0 | 3) {
            ("scalar_known_bytes", Ok(u64::from(records)))
        } else {
            ("scalar_unchecked_bytes", Err(why::CONSTANT_BUFFER))
        };
        let desc = Vsharp::decode(&[0x1000, 0, records, oob << 28]);
        {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_SOURCE_SCALAR_SIZE, class, "E"));
            assert_eq!(source_scalar_size_with(&desc, &mut evaluation), want);
        }
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_UNIFORM_SCALAR_SIZE, class, "E"));
        assert_eq!(uniform_scalar_size_with(&desc, &mut evaluation), want);
    }

    let words = [0x1000, 0, 4, 0];
    let complete = words.map(Some);
    let exact_word_cases: [(&str, &[u32], Option<&[Option<u32>]>, Result<u32, &str>); 5] = [
        ("user_word_direct_known", &words, None, Ok(words[0])),
        ("user_word_captured_known", &[], Some(&complete), Ok(words[0])),
        ("user_word_direct_short", &[], None, Err(why::USER_SHORT)),
        ("user_word_captured_short", &[], Some(&[]), Err(why::USER_SHORT)),
        ("user_word_captured_unproved", &[], Some(&[None]), Err(why::USER_ABSENT)),
    ];
    for (class, user, known, want) in exact_word_cases {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(COPY_ADDRESS_INPUT, class, "E"));
        assert_eq!(user_word_with(user, known, 0, &mut evaluation), want);
    }
    for (row, kind) in [(COPY_ADDRESS_INPUT, "E"), (COPY_STORE_DESCRIPTOR, "P"), (COPY_SOURCE_DESCRIPTOR, "P")] {
        for (class, user, known) in [
            ("user_descriptor_direct_known", &words[..], None),
            ("user_descriptor_captured_known", &[][..], Some(&complete[..])),
        ] {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, class, kind));
            assert_eq!(user_descriptor_with(user, known, 0, &mut evaluation).unwrap().raw, words);
        }
        // All four descriptor positions are required. A captured absence
        // retains priority over a later slot beyond the capture.
        for offset in 0..4 {
            {
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, "user_descriptor_direct_short", kind));
                assert_eq!(user_descriptor_with(&words[..offset], None, 0, &mut evaluation).err(), Some(why::USER_SHORT));
            }
            {
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, "user_descriptor_captured_short", kind));
                assert_eq!(user_descriptor_with(&[], Some(&complete[..offset]), 0, &mut evaluation).err(), Some(why::USER_SHORT));
            }
            let mut incomplete = complete;
            incomplete[offset] = None;
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, "user_descriptor_captured_unproved", kind));
            assert_eq!(user_descriptor_with(&[], Some(&incomplete[..=offset]), 0, &mut evaluation).err(), Some(why::USER_ABSENT));
        }
    }

    fn descriptor(stride: u32, swizzle: u32, add_tid: bool, select: u16, format: u8) -> Vsharp {
        Vsharp::decode(&[0x1000, (stride << 16) | (swizzle << 30), 64,
            u32::from(select) | (u32::from(format) << 12) | (u32::from(add_tid) << 23)])
    }
    const IDENTITY: u16 = 0b111_110_101_100;
    for row in [COPY_STORE_FLAGS, COPY_SOURCE_FLAGS, COPY_UNIFORM_FLAGS] {
        // RDNA2 ISA Table 37 supplies the independent ADD_TID and two
        // swizzle bits. SWIZZLE_ENABLE (bit 31) and ADD_TID reach the refusal;
        // CACHE_SWIZZLE (bit 30) picks cache banks and changes no address.
        for swizzle in 0..4 {
            for add_tid in [false, true] {
                let v = descriptor(0, swizzle, add_tid, 0, 0);
                let (class, want) = if swizzle & 2 == 0 && !add_tid {
                    ("untyped_linear", Ok(()))
                } else {
                    ("addressing", Err(why::ADDRESSING))
                };
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, class, "E"));
                assert_eq!(buffer_layout_with(&v, false, 1, &mut evaluation), want);
                assert_eq!(buffer_layout_with(&v, false, 1, &mut Evaluation::off()), want);
            }
        }
        // RDNA2 unified format enumerants: UINT and SINT cover all four
        // vector widths. FLOAT carries a different value-preservation rule.
        for (i, formats) in [[20, 21, 22], [62, 63, 64], [72, 73, 74], [75, 76, 77]].into_iter().enumerate() {
            let dwords = i as u8 + 1;
            let stride = 4 * u32::from(dwords);
            for (index, format) in formats.into_iter().enumerate() {
                let v = descriptor(stride, 0, false, IDENTITY, format);
                let (class, want) = if index == 2 { ("format_not_dwords", Err(why::FORMAT)) }
                    else { ("typed_linear", Ok(())) };
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, class, "E"));
                assert_eq!(buffer_layout_with(&v, true, dwords, &mut evaluation), want);
            }
        }
        for (class, v, want) in [
            ("unlisted_format", descriptor(4, 0, false, IDENTITY, 0), Err(why::FORMAT)),
            ("format_not_dwords", descriptor(4, 0, false, IDENTITY, 11), Err(why::FORMAT)),
            ("component_select", descriptor(4, 0, false, IDENTITY ^ 1, 20), Err(why::SWIZZLE)),
            ("stride", descriptor(8, 0, false, IDENTITY, 20), Err(why::STRIDE)),
        ] {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(row, class, "E"));
            assert_eq!(buffer_layout_with(&v, true, 1, &mut evaluation), want);
        }
    }

    (batch, expected)
}

#[test]
fn fixcompa_forwarding_observation_uses_the_ordinary_copy_semantics() {
    use crate::gpu::native_frame::issue::allwhy::what_if::{Policy, Scope};

    let src = 0x1000;
    let dst = 0x2000;
    let shape = CopyShape {
        nodes: vec![Nd::Const(src), Nd::Ld(0, 0), Nd::Const(dst)].into(),
        dep: vec![false; 3].into(),
        reqs: vec![Req::None].into(),
        guards: Vec::new(),
        stores: vec![StoreRec { addr: 2, req: Req::None, data: vec![1] }],
    };
    let word = |_| Err("this program has no uniform load");
    let at = At { queue: 1, submit: 2, seq: 3, packet: 0x3000 };
    let mut scope = Scope::default();
    scope.native_seal_capture = Some(4);
    {
        let mut trace = Trace::<true>::new(Some(&mut scope), at);
        let mut recording = trace.native_decision_trace().unwrap();
        let copied = dispatch_copy_with(&shape, &[], 0, [1; 3], [1; 3], true, &word, &mut recording).unwrap();
        let strict = dispatch_copy(&shape, &[], 0, [1; 3], [1; 3], true, &word).unwrap();
        assert_eq!((copied.src, copied.dst), (strict.src, strict.dst));
        assert_eq!(copied.source_of(dst), strict.source_of(dst));

        let error = dispatch_copy_with(&shape, &[], 0, [1; 3], [1; 3], false, &word, &mut recording).unwrap_err();
        assert_eq!(error, dispatch_copy(&shape, &[], 0, [1; 3], [1; 3], false, &word).unwrap_err());
    }
    let events = On::seal_batch(&mut scope).events().collect::<Vec<_>>();
    let whole = events.iter().filter(|(_, _, input)| input.row == COPY_WHOLE_GROUPS)
        .map(|(witness, _, _)| witness.branch()).collect::<Vec<_>>();
    assert_eq!(whole, ["wifcomp.copy.whole_groups.pass", "wifcomp.copy.whole_groups.fail"]);
    let count = events.len();

    {
        let mut shadow = Trace::<true>::new(Some(&mut scope), at);
        shadow.copy_proof(&shape, &[], 0, [1; 3], [1; 3], true, &word);
    }
    assert_eq!(On::seal_batch(&mut scope).events().count(), count);
}
