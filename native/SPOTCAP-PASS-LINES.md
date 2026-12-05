Both boots completed without a crash. Each receipt names one session folder. After path conversion with `cygpath`, the raw log must be `dsport.log` in that folder. Each view must use its own raw log.

At least one view opened a spot pass. Every window has matching open and close counts, zero unclosed passes and orphan closes, and exactly 128 flips. The report shows `pass_flips` out of `flips`. It also shows `batches_crossed_max`, `batches_crossed` in `0:<count>,1:<count>,2+:<count>` form, and `batches_unread`. The batch counts are informational. Changes across the encoder's observed recording batches are counted in packet issue order, and a closed pass with no sample or missing samples is counted in `batches_unread`.

In every window, attributed plus other equals draws in pass, the `SPOT_DRAW` counts add up to draws in pass, and overflow is zero.

Every `SPOT_DRAW` identifies the caller, site, import, and draw form. The import must be nonempty and different from `-`. The form is `DrawIndexOffset`, `DrawIndexIndirectMulti`, `walk_single_mask`, `walk_dual_mask`, `model_indirect`, or `other`. A known kind is decimal and a known mask is 16 hex digits. Only `kind` and `mask` may print `-`, and they do so when unread. `form` and `import` never print `-`. Dual masks report both selectors separated by a comma.

A paired `SPOT_DRAW` has nonzero 16-digit hex pair, VS, and PS hashes. A pairless draw has `-` for the pair, an explicit reason, and either `-` or a nonzero 16-digit hex hash for each shader stage. The stage hashes are witnesses only. They must never be used as native shader source. Paired rows use the retained old-core P3a code hashes. Pairless fallback uses the old core's `spot_code_hash`.

The report counts draws by pairless reason for each view and prints zero for known reasons with no draws. Only `unsupported_draw_form` and `no_fragment` can pass. `no_fragment` requires a retained old-core VS hash and a missing PS, shown as `ps=-`. A positive count for `recorder_unsettled`, `packet_not_recorded`, or any other diagnostic reason holds the result.

Each view has exactly one `SPOT_CLEAR` for caller `0xa12ef4`. It has one field each for `label`, `view`, `caller`, `no_op`, `fills_emitted`, `partial`, and `unobserved`. Counts are decimal integers. `fills_emitted` and `partial` may say `unobserved`. Those unobserved measurements are informational.
