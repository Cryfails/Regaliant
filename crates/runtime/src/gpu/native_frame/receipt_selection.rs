//! Receipt resolution for the actual native replay selection.

use super::compute::{ComputeId, ComputeLookup};
use super::forms::FormKey;
use super::issue::allwhy::what_if::translation_seal::{Adopted, stored};
use super::issue::seam::{GfxStage, GraphicsKey, GraphicsProgram, ShaderStore};
use ash::vk;
use rdna::seal::{Evaluation, EvaluationPolicy};
use rdna::translate::Stage;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

pub(crate) const CHECK: &str = "shader.receipt.lookup";

type StoreRead = Result<Arc<Adopted>, &'static str>;
pub(crate) type ReceiptOrigin = Result<Arc<Adopted>, MissingReceipt>;

pub(crate) struct MissingReceipt {
    pub(crate) name: &'static str,
    pub(crate) cause: &'static str,
}

type GraphicsSelection = (GraphicsKey, GfxStage, vk::ShaderEXT, Option<usize>);

#[derive(Default)]
pub(crate) struct GraphicsCache(HashMap<GraphicsSelection, StoreRead>);

pub(crate) enum Lookup<'a> {
    GraphicsBound {
        store: &'a dyn ShaderStore,
        key: &'a GraphicsKey,
        stage: GfxStage,
        program: &'a GraphicsProgram,
        shader: vk::ShaderEXT,
    },
    GraphicsStop {
        store: &'a dyn ShaderStore,
        key: &'a GraphicsKey,
        stage: GfxStage,
        name: &'static str,
    },
    FormStop {
        store: &'a dyn ShaderStore,
        key: &'a FormKey,
        name: &'static str,
    },
    ComputeBound {
        store: &'a dyn ShaderStore,
        id: &'a ComputeId,
        form: ComputeLookup<'a>,
        shader: vk::ShaderEXT,
    },
    ComputeStop {
        store: &'a dyn ShaderStore,
        id: &'a ComputeId,
        name: &'static str,
        lookup_name: &'static str,
        selector: Option<u64>,
    },
    TranslatedStop {
        stage: Stage,
        program: u64,
        origin: Option<Adopted>,
    },
    GraphicsKeyStop {
        stage: Stage,
        program: u64,
        slot: Option<u8>,
        cause: &'static str,
    },
    Substitute {
        stage: Stage,
        shader: Option<vk::ShaderEXT>,
        reason: &'static str,
    },
}

impl Lookup<'_> {
    pub(crate) fn stage(&self) -> Stage {
        match *self {
            Self::GraphicsBound { stage, .. } | Self::GraphicsStop { stage, .. } => match stage {
                GfxStage::Vertex => Stage::Vertex,
                GfxStage::Pixel => Stage::Fragment,
            },
            Self::FormStop { .. } => Stage::Fragment,
            Self::ComputeBound { .. } | Self::ComputeStop { .. } => Stage::Compute,
            Self::TranslatedStop { stage, .. }
            | Self::GraphicsKeyStop { stage, .. }
            | Self::Substitute { stage, .. } => stage,
        }
    }

    pub(crate) fn identity(&self) -> (u64, &'static str) {
        let mut hash = DefaultHasher::new();
        self.stage().hash(&mut hash);
        let route = match *self {
            Self::GraphicsBound {
                key,
                stage,
                program,
                shader,
                ..
            } => {
                graphics_selection(key, stage, program, shader).hash(&mut hash);
                if stage == GfxStage::Pixel && program.form.is_some() {
                    "form object"
                } else {
                    "graphics object"
                }
            }
            Self::GraphicsStop { key, name, .. } => {
                (key, name).hash(&mut hash);
                "graphics store stop"
            }
            Self::FormStop { key, name, .. } => {
                (key, name).hash(&mut hash);
                "second form stop"
            }
            Self::ComputeBound {
                id, form, shader, ..
            } => {
                (id, shader).hash(&mut hash);
                match form {
                    ComputeLookup::Id => "compute id",
                    ComputeLookup::Header(header) => {
                        (header.rsrc2, header.local).hash(&mut hash);
                        "compute header"
                    }
                    ComputeLookup::Specs(specs, addresses) => {
                        (specs, addresses).hash(&mut hash);
                        "compute resources"
                    }
                }
            }
            Self::ComputeStop {
                id,
                name,
                lookup_name,
                selector,
                ..
            } => {
                (id, name, lookup_name, selector).hash(&mut hash);
                "compute store stop"
            }
            Self::TranslatedStop {
                program,
                ref origin,
                ..
            } => {
                (program, origin.as_ref().map(Adopted::identity)).hash(&mut hash);
                "in-process stage stop"
            }
            Self::GraphicsKeyStop {
                program,
                slot,
                cause,
                ..
            } => {
                (program, slot, cause).hash(&mut hash);
                "graphics key stop"
            }
            Self::Substitute { shader, reason, .. } => {
                (shader, reason).hash(&mut hash);
                "substitute"
            }
        };
        route.hash(&mut hash);
        (hash.finish(), route)
    }

    fn read(self, cache: &mut GraphicsCache) -> StoreRead {
        match self {
            Self::GraphicsBound {
                store,
                key,
                stage,
                program,
                shader,
            } => {
                let selected = graphics_selection(key, stage, program, shader);
                cache
                    .0
                    .entry(selected)
                    .or_insert_with(|| {
                        if selected.3.is_some() {
                            if program.pixel != Some(shader) {
                                return Err("selected_form_object_differs");
                            }
                            store.what_if_form_origin(program).ok_or(stored::ABSENT)
                        } else {
                            store.what_if_bound_graphics(key, stage, shader)
                        }
                    })
                    .clone()
            }
            Self::GraphicsStop {
                store,
                key,
                stage,
                name,
            } => store.what_if_stopped_graphics(key, stage, name),
            Self::FormStop { store, key, name } => {
                store.what_if_form_refusal(key, name).ok_or(stored::ABSENT)
            }
            Self::ComputeBound {
                store,
                id,
                form,
                shader,
            } => store.what_if_bound_compute(id, form, shader),
            Self::ComputeStop {
                store,
                id,
                name,
                lookup_name,
                selector,
            } => store.what_if_stopped_compute(id, name, lookup_name, selector),
            Self::TranslatedStop { origin, .. } => origin.map(Arc::new).ok_or(stored::ABSENT),
            Self::GraphicsKeyStop { cause, .. } => Err(cause),
            // A lax or private probe object cannot inherit the original
            // store object's authority, even if it has the same code hash.
            Self::Substitute { reason, .. } => Err(reason),
        }
    }
}

fn graphics_selection(
    key: &GraphicsKey,
    stage: GfxStage,
    program: &GraphicsProgram,
    shader: vk::ShaderEXT,
) -> GraphicsSelection {
    let form = (stage == GfxStage::Pixel && program.form.is_some())
        .then(|| std::ptr::from_ref(program) as usize);
    (*key, stage, shader, form)
}

fn lookup<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    request: Lookup<'_>,
    cache: &mut GraphicsCache,
) -> ReceiptOrigin {
    match request.read(cache) {
        Ok(origin) => rdna::decide!(P, evaluation, "shader.receipt.lookup.present", Ok(origin)),
        Err(cause) => rdna::decide!(
            P,
            evaluation,
            "shader.receipt.lookup.absent",
            Err(MissingReceipt {
                name: stored::ABSENT,
                cause
            })
        ),
    }
}

// The binder, admission or named-stop consumer has committed to the
// selection before calling here. Speculative lookups do not call adopt.
pub(crate) fn adopt<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    request: Lookup<'_>,
    cache: &mut GraphicsCache,
) -> ReceiptOrigin {
    let result = lookup(evaluation, request, cache);
    rdna::consume_decision!(P, evaluation, "shader.receipt.lookup.consume", result)
}
