//! Constants of the temporal anti-aliasing passes (`taa::*`).
//!
//! Every TAA pass only needs image sizes, so they use
//! [`super::common::ExtentConstants`] and
//! [`super::common::InputOutputExtentConstants`]:
//!
//! | entry                                  | constants                      |
//! |----------------------------------------|--------------------------------|
//! | `taa::reproject_history::reproject_history_cs` | input/output sizes      |
//! | `taa::filter_history::filter_history_cs` | input/output sizes           |
//! | `taa::input_prob::input_prob_cs`       | `ExtentConstants` = input size |
//! | `taa::taa::taa_cs`                     | input/output sizes             |
