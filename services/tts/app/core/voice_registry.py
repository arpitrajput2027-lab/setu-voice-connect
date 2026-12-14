
from enum import StrEnum


class VoiceName(StrEnum):
    # Male voices
    SATVIK = "satvik"
    ANIRBAN = "anirban"
    NAKUL = "nakul"
    VASANT = "vasant"
    SIDDHANT = "siddhant"

    # Female voices
    CHARVI = "charvi"
    AHANA = "ahana"
    VAIDEHI = "vaidehi"
    MALINI = "malini"
    JAHNAVI = "jahnavi"


VOICE_METADATA = {
        VoiceName.SATVIK: {
            "name": "Satvik",
            "gender": "male",
        },
        VoiceName.ANIRBAN: {
            "name": "Anirban",
            "gender": "male",
        },
        VoiceName.NAKUL: {
            "name": "Nakul",
            "gender": "male",
        },
        VoiceName.VASANT: {
            "name": "Vasant",
            "gender": "male",
        },
        VoiceName.SIDDHANT: {
            "name": "Siddhant",
            "gender": "male",
        },
        VoiceName.CHARVI: {
            "name": "Charvi",
            "gender": "female",
        },
        VoiceName.AHANA: {
            "name": "Ahana",
            "gender": "female",
        },
        VoiceName.VAIDEHI: {
            "name": "Vaidehi",
            "gender": "female",
        },
        VoiceName.MALINI: {
            "name": "Malini",
            "gender": "female",
        },
        VoiceName.JAHNAVI: {
            "name": "Jahnavi",
            "gender": "female",
        },
    }

