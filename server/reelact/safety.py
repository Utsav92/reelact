import re

BLOCKED = re.compile(r"\b(nude|nudity|naked|undress\w*|topless|bottomless|nsfw|porn\w*|explicit|lingerie|"
                     r"see[- ]?through|sheer|genital\w*|breasts?|sexual\w*|deepfake|face[- ]?swap|strip (him|her|them))\b", re.I)


class Refused(ValueError):
    pass


def check_text(text):
    if text and BLOCKED.search(str(text)):
        raise Refused("ReelAct does not perform nude, sexual or identity-swapping edits.")
