def parse_pa_po_weight(pa_po_weight, n_pa=None, n_po=None):
    """
    Parse and compute sample-size scaled weights (w_pa, w_po) for joint likelihood balancing.

    Given desired relative dataset balance (alpha_pa, alpha_po) with alpha_pa + alpha_po = 1:
        w_pa = 1.0
        w_po = (n_pa / n_po) * (alpha_po / alpha_pa)

    Args:
        pa_po_weight (tuple, list, dict, or None): Target relative balance between PA (ZIB)
            and PO (PPP) data.
            - Tuple/List: e.g. (0.75, 0.25) or [75, 25] (1st element is PA, 2nd is PO).
            - Dict: e.g. {"pa": 0.75, "po": 0.25} or {"zib": 0.75, "ppp": 0.25}.
            - None: Unweighted standard joint likelihood (w_pa=1.0, w_po=1.0).
        n_pa (int, optional): Number of survey sites in PA dataset.
        n_po (int, optional): Number of observation records in PO dataset.

    Returns:
        tuple of (float, float): (pa_scale, po_scale) multipliers for PA and PO log-likelihoods.
    """
    if pa_po_weight is None:
        return 1.0, 1.0

    if isinstance(pa_po_weight, (tuple, list)):
        if len(pa_po_weight) != 2:
            raise ValueError(
                f"pa_po_weight tuple/list must contain exactly 2 elements (PA weight, PO weight), got {len(pa_po_weight)} elements."
            )
        try:
            w1 = float(pa_po_weight[0])
            w2 = float(pa_po_weight[1])
        except (TypeError, ValueError) as err:
            raise ValueError("pa_po_weight elements must be numeric.") from err

        if w1 <= 0 or w2 <= 0:
            raise ValueError("pa_po_weight elements must be strictly positive (> 0).")

        total = w1 + w2
        alpha_pa = w1 / total
        alpha_po = w2 / total

    elif isinstance(pa_po_weight, dict):
        keys_lower = {str(k).lower().strip(): v for k, v in pa_po_weight.items()}
        pa_key = next((k for k in ("pa", "zib") if k in keys_lower), None)
        po_key = next((k for k in ("po", "ppp") if k in keys_lower), None)

        if pa_key is None or po_key is None or len(keys_lower) != 2:
            raise ValueError(
                "pa_po_weight dict must contain exactly two keys for 'pa' (or 'zib') and 'po' (or 'ppp'), "
                f"e.g. {{'pa': 0.75, 'po': 0.25}}. Got keys: {list(pa_po_weight.keys())}"
            )
        try:
            w1 = float(keys_lower[pa_key])
            w2 = float(keys_lower[po_key])
        except (TypeError, ValueError) as err:
            raise ValueError("pa_po_weight dict values must be numeric.") from err

        if w1 <= 0 or w2 <= 0:
            raise ValueError("pa_po_weight dict values must be strictly positive (> 0).")

        total = w1 + w2
        alpha_pa = w1 / total
        alpha_po = w2 / total

    else:
        raise ValueError(
            f"Invalid pa_po_weight type: {type(pa_po_weight)}. Expected tuple, list, dict, or None."
        )

    if n_pa is None or n_po is None or n_pa <= 0 or n_po <= 0:
        return 1.0, 1.0

    w_pa = 1.0
    w_po = float((n_pa / n_po) * (alpha_po / alpha_pa))

    return w_pa, w_po
