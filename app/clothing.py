"""Clothing options and prompt fragments (same contract as 3by4)."""

from __future__ import annotations

DEFAULT_CLOTHING = "business_suit"
DEFAULT_CLOTHING_COLOR = "navy"

CLOTHING_OPTIONS = {
    "business_suit": (
        "a conservative buttoned business suit jacket with lapels over a "
        "plain collared dress shirt — never a t-shirt, tank, hoodie, or sweater"
    ),
    "shirt_blouse": (
        "a neat buttoned collared dress shirt or blouse with a visible collar "
        "and placket — never a crew-neck t-shirt, tank top, or undershirt"
    ),
    "casual_neutral": (
        "plain neutral smart-casual clothing with a collar or neat neckline "
        "and no logos — never the original casual t-shirt if it is informal"
    ),
    "original": "the person's original clothing exactly as shown in the input",
}
CLOTHING_COLORS = {
    "navy": "deep navy blue",
    "black": "black",
    "gray": "medium gray",
    "white": "plain white",
    "beige": "light beige",
    "brown": "dark brown",
    "burgundy": "burgundy red",
}



def normalize_clothing(clothing: str | None, clothing_color: str | None) -> tuple[str, str]:
    """Return validated (clothing, clothing_color). Raises ValueError on bad keys."""
    c = (clothing or DEFAULT_CLOTHING).strip() or DEFAULT_CLOTHING
    color = (clothing_color or DEFAULT_CLOTHING_COLOR).strip() or DEFAULT_CLOTHING_COLOR
    if c not in CLOTHING_OPTIONS:
        raise ValueError("invalid_clothing")
    if color not in CLOTHING_COLORS:
        raise ValueError("invalid_clothing_color")
    return c, color


def clothing_prompt_fragment(clothing: str, clothing_color: str) -> str:
    """Return the clothing paragraph for the user's garment and color choice."""
    if clothing not in CLOTHING_OPTIONS:
        raise KeyError(clothing)
    if clothing != "original" and clothing_color not in CLOTHING_COLORS:
        raise KeyError(clothing_color)

    match clothing:
        case "original":
            return (
                "Clothing: keep the person's original clothing exactly as shown "
                "in the input. Do not change the garment type or color."
            )
        case "business_suit":
            match clothing_color:
                case "navy":
                    return (
                        "Clothing: put the person in a conservative buttoned "
                        "business suit jacket with lapels in deep navy blue, "
                        "worn over a plain white collared dress shirt. The suit "
                        "jacket must be deep navy blue. Remove the original "
                        "garment entirely. Do not use a t-shirt, tank, hoodie, "
                        "or sweater."
                    )
                case "black":
                    return (
                        "Clothing: put the person in a conservative buttoned "
                        "business suit jacket with lapels in black, worn over a "
                        "plain white collared dress shirt. The suit jacket must "
                        "be black. Remove the original garment entirely. Do not "
                        "use a t-shirt, tank, hoodie, or sweater."
                    )
                case "gray":
                    return (
                        "Clothing: put the person in a conservative buttoned "
                        "business suit jacket with lapels in medium gray, worn "
                        "over a plain white collared dress shirt. The suit "
                        "jacket must be medium gray. Remove the original "
                        "garment entirely. Do not use a t-shirt, tank, hoodie, "
                        "or sweater."
                    )
                case "white":
                    return (
                        "Clothing: put the person in a conservative buttoned "
                        "business suit jacket with lapels in plain white, worn "
                        "over a plain white collared dress shirt. The suit "
                        "jacket must be plain white. Remove the original "
                        "garment entirely. Do not use a t-shirt, tank, hoodie, "
                        "or sweater."
                    )
                case "beige":
                    return (
                        "Clothing: put the person in a conservative buttoned "
                        "business suit jacket with lapels in light beige, worn "
                        "over a plain white collared dress shirt. The suit "
                        "jacket must be light beige. Remove the original "
                        "garment entirely. Do not use a t-shirt, tank, hoodie, "
                        "or sweater."
                    )
                case "brown":
                    return (
                        "Clothing: put the person in a conservative buttoned "
                        "business suit jacket with lapels in dark brown, worn "
                        "over a plain white collared dress shirt. The suit "
                        "jacket must be dark brown. Remove the original "
                        "garment entirely. Do not use a t-shirt, tank, hoodie, "
                        "or sweater."
                    )
                case "burgundy":
                    return (
                        "Clothing: put the person in a conservative buttoned "
                        "business suit jacket with lapels in burgundy red, worn "
                        "over a plain white collared dress shirt. The suit "
                        "jacket must be burgundy red. Remove the original "
                        "garment entirely. Do not use a t-shirt, tank, hoodie, "
                        "or sweater."
                    )
        case "shirt_blouse":
            match clothing_color:
                case "navy":
                    return (
                        "Clothing: put the person in a neat buttoned collared "
                        "dress shirt or blouse with a visible collar and "
                        "placket in deep navy blue. The shirt or blouse must "
                        "be deep navy blue. Remove the original garment "
                        "entirely. Do not use a crew-neck t-shirt, tank top, "
                        "or undershirt."
                    )
                case "black":
                    return (
                        "Clothing: put the person in a neat buttoned collared "
                        "dress shirt or blouse with a visible collar and "
                        "placket in black. The shirt or blouse must be black. "
                        "Remove the original garment entirely. Do not use a "
                        "crew-neck t-shirt, tank top, or undershirt."
                    )
                case "gray":
                    return (
                        "Clothing: put the person in a neat buttoned collared "
                        "dress shirt or blouse with a visible collar and "
                        "placket in medium gray. The shirt or blouse must be "
                        "medium gray. Remove the original garment entirely. Do "
                        "not use a crew-neck t-shirt, tank top, or undershirt."
                    )
                case "white":
                    return (
                        "Clothing: put the person in a neat buttoned collared "
                        "dress shirt or blouse with a visible collar and "
                        "placket in plain white. The shirt or blouse must be "
                        "plain white. Remove the original garment entirely. Do "
                        "not use a crew-neck t-shirt, tank top, or undershirt."
                    )
                case "beige":
                    return (
                        "Clothing: put the person in a neat buttoned collared "
                        "dress shirt or blouse with a visible collar and "
                        "placket in light beige. The shirt or blouse must be "
                        "light beige. Remove the original garment entirely. Do "
                        "not use a crew-neck t-shirt, tank top, or undershirt."
                    )
                case "brown":
                    return (
                        "Clothing: put the person in a neat buttoned collared "
                        "dress shirt or blouse with a visible collar and "
                        "placket in dark brown. The shirt or blouse must be "
                        "dark brown. Remove the original garment entirely. Do "
                        "not use a crew-neck t-shirt, tank top, or undershirt."
                    )
                case "burgundy":
                    return (
                        "Clothing: put the person in a neat buttoned collared "
                        "dress shirt or blouse with a visible collar and "
                        "placket in burgundy red. The shirt or blouse must be "
                        "burgundy red. Remove the original garment entirely. "
                        "Do not use a crew-neck t-shirt, tank top, or "
                        "undershirt."
                    )
        case "casual_neutral":
            match clothing_color:
                case "navy":
                    return (
                        "Clothing: put the person in plain smart-casual "
                        "clothing with a collar or neat neckline and no logos, "
                        "in deep navy blue. The garment must be deep navy "
                        "blue. Remove the original garment entirely. Do not "
                        "keep the original informal t-shirt."
                    )
                case "black":
                    return (
                        "Clothing: put the person in plain smart-casual "
                        "clothing with a collar or neat neckline and no logos, "
                        "in black. The garment must be black. Remove the "
                        "original garment entirely. Do not keep the original "
                        "informal t-shirt."
                    )
                case "gray":
                    return (
                        "Clothing: put the person in plain smart-casual "
                        "clothing with a collar or neat neckline and no logos, "
                        "in medium gray. The garment must be medium gray. "
                        "Remove the original garment entirely. Do not keep "
                        "the original informal t-shirt."
                    )
                case "white":
                    return (
                        "Clothing: put the person in plain smart-casual "
                        "clothing with a collar or neat neckline and no logos, "
                        "in plain white. The garment must be plain white. "
                        "Remove the original garment entirely. Do not keep "
                        "the original informal t-shirt."
                    )
                case "beige":
                    return (
                        "Clothing: put the person in plain smart-casual "
                        "clothing with a collar or neat neckline and no logos, "
                        "in light beige. The garment must be light beige. "
                        "Remove the original garment entirely. Do not keep "
                        "the original informal t-shirt."
                    )
                case "brown":
                    return (
                        "Clothing: put the person in plain smart-casual "
                        "clothing with a collar or neat neckline and no logos, "
                        "in dark brown. The garment must be dark brown. "
                        "Remove the original garment entirely. Do not keep "
                        "the original informal t-shirt."
                    )
                case "burgundy":
                    return (
                        "Clothing: put the person in plain smart-casual "
                        "clothing with a collar or neat neckline and no logos, "
                        "in burgundy red. The garment must be burgundy red. "
                        "Remove the original garment entirely. Do not keep "
                        "the original informal t-shirt."
                    )
    raise KeyError((clothing, clothing_color))
