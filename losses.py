def ber(dec, gt):
    k = len(gt)
    error = abs(dec - gt).sum()
    error = error / k
    return error
