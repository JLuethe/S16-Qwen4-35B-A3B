def split_tags(text):
    return [piece.strip() for piece in text.split(",") if piece.strip()]
