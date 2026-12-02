mod sites;

pub(crate) use sites::{install_sites, plan_sites};

fn site_groups() -> impl Iterator<Item = sites::Sites> {
    std::iter::empty()
}
