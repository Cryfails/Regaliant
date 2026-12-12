use super::*;

impl<D: ImageDiagnostics> NativeImages<D> {
    /// The parity test uses the dense route with fully resident saved texels so that
    /// it exercises PRT capture independently of the physical device's sparse offer.
    pub(in crate::gpu::native_frame) fn parity_dense_picture(&mut self, base: u64) {
        let entry = self
            .active
            .surfaces
            .get_mut(&base)
            .expect("uploaded texture");
        let layout = entry.layout.as_ref().expect("saved texture layout");
        assert_eq!((entry.levels, entry.layers, entry.samples), (1, 1, 1));
        assert!(entry.dense.is_none() && entry.sparse.is_none());
        entry.dense = Some(sparse::dense::Dense {
            fallback: name::PRT_SPARSE_UNSUPPORTED,
            base,
            slice: layout.slice_size,
            layers: 1,
            lo: 0,
            hi: layout.slice_size,
            view: None,
            mips: 0..1,
            spans: Vec::new(),
            depth_runs: None,
        });
    }

    /// A view lookup before any command has an AllWhy owner. Its failure must
    /// stay a frame event and must not become a command hole at the final fence.
    pub(in crate::gpu::native_frame) fn parity_unowned_view(
        &mut self,
        absent: u64,
    ) -> Result<vk::ImageView, &'static str> {
        self.view(
            absent,
            ViewKey {
                ty: vk::ImageViewType::TYPE_2D.as_raw(),
                format: vk::Format::R8G8B8A8_UNORM.as_raw(),
                aspect: vk::ImageAspectFlags::COLOR.as_raw(),
                comps: [0; 4],
                levels: (0, 1),
                layers: (0, 1),
                min_lod: 0, slices: (0, 0),
                purpose: Purpose::Sampled,
            },
        )
    }
}
