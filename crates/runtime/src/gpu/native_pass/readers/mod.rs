mod sites;

pub(crate) use sites::{install_sites, plan_sites};
pub(super) use sites::{arm, end, stop, MAX_EPOCH};

fn site_groups() -> impl Iterator<Item = sites::Sites> {
    std::iter::empty()
}
