"""Explicit CoLoss patch size/count arguments with legacy-script compatibility."""


def add_coloss_patch_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cv_patch_len", type=int, default=None,
                       help="Time points per CoLoss patch; must divide pred_len")
    group.add_argument("--cv_num_patches", type=int, default=None,
                       help="Number of CoLoss time patches; must divide pred_len")
    group.add_argument("--loss_patchlen", dest="_legacy_cv_patch_count", type=int, default=None,
                       help="Deprecated patch-count divisor; retains the original script behavior")


def resolve_coloss_patch_arguments(args, parser=None):
    """Resolve size and count once; legacy/default settings retain old run IDs."""
    def fail(message):
        if parser is not None:
            parser.error(message)
        raise ValueError(message)

    horizon = args.pred_len
    length = args.cv_patch_len
    count = args.cv_num_patches
    legacy = getattr(args, "_legacy_cv_patch_count", None)
    if horizon <= 0:
        fail("pred_len must be positive")
    if sum(value is not None for value in (length, count, legacy)) > 1:
        fail("Choose only one of cv_patch_len, cv_num_patches, or loss_patchlen")

    if length is not None or count is not None:
        value = length if length is not None else count
        if value <= 0 or value > horizon or horizon % value:
            fail("CoLoss patch length/count must be a positive divisor of pred_len")
        if length is not None:
            count = horizon // length
        else:
            length = horizon // count
        tag = f"cvpatches{count}_cvpatchlen{length}"
    else:
        # Former loss_patchlen was used as a divisor, with integer truncation.
        # Reproduce its effective partition, even when the requested count differed.
        divisor = 1 if legacy is None else legacy
        if divisor <= 0:
            fail("Legacy loss_patchlen must be positive")
        length = horizon // divisor
        valid = length > 0 and horizon % length == 0
        active = (getattr(args, "add_loss", None) == "coloss"
                  and getattr(args, "beta_add_loss", 1.0) != 0)
        if not valid and active:
            fail("Legacy CoLoss setting cannot partition pred_len; use cv_patch_len or cv_num_patches")
        count = horizon // length if valid else divisor
        length = length if valid else None
        tag = f"patchlen{divisor}"

    args.cv_patch_len = length
    args.cv_num_patches = count
    args.cv_patch_tag = tag
    if hasattr(args, "_legacy_cv_patch_count"):
        del args._legacy_cv_patch_count
    return args
