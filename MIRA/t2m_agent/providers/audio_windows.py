def drop_empty_trailing_audio_windows(inputs):
    """Remove trailing chunks yielding zero encoder tokens for one audio sample.

    MusicFlamingo conv2/avg-pool map L mel frames to ((L+1)//2)//2
    tokens. A sub-frame decoding tail can yield no tokens, but the upstream
    timestamp builder still attempts to map that chunk past the last sample.
    """
    mask = inputs.get("input_features_mask")
    features = inputs.get("input_features")
    if mask is None or features is None:
        return inputs
    lengths = ((mask.sum(-1).long() + 1) // 2) // 2
    keep = lengths > 0
    if bool(keep.all()):
        return inputs
    if not bool(keep.any()):
        raise ValueError("Audio has no usable encoder tokens")
    count = int(keep.sum().item())
    if not bool(keep[:count].all()):
        raise ValueError("Empty non-trailing audio window; refusing to alter timing")
    inputs["input_features"] = features[:count]
    inputs["input_features_mask"] = mask[:count]
    return inputs
