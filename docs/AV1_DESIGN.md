# AV1 Design Lock

AV1 is a direct qV2 extension. On ordinary 2D segmentation datasets, AV1
uses qV2's EA definition, audit gate, control strength, signed site-gap
coefficients, aggregation adjustment, trust mechanism and rollback without
modification.

Volumetric adaptation is capability-based rather than dataset-name-based. If
every client exposes complete `image.npy` and `mask.npy` cases, AV1 audits one
Dice value per patient, uses training-case counts for the FedAvg baseline from
round one, and scales the client-weight cap with the number of sites. The qV2
macro-site EA remains unchanged; case counts affect uncertainty and baseline
aggregation only, not the EA center.

AV1 does not inherit qV3's case-weighted EA, dynamic EA target, remapped
penalty strength or range mixture. Test data never enters training control.
