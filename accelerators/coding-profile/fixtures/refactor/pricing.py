def quote(subtotal, premium=False):
    if subtotal < 0:
        raise ValueError("subtotal")
    if premium:
        return subtotal - subtotal // 10
    return subtotal

def savings(subtotal, premium=False):
    if subtotal < 0:
        raise ValueError("subtotal")
    return subtotal // 10 if premium else 0
