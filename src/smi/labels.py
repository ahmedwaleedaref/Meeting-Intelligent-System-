"""Label definitions for the MRDA tag -> class mapping."""

from types import MappingProxyType
from typing import Final

LABELS: Final[tuple[str, ...]] = ("cs", "co", "aa", "bk", "ar", "cc", "other")

# Difference between LABELS and TARGET_LABELS is that the latter does not include "other". Will be used for evaluation metrics.
 
TARGET_LABELS: Final[tuple[str, ...]] = ("cs", "co", "aa", "bk", "ar", "cc")

RAW_TAG_TO_LABEL: Final = MappingProxyType({
    "cs": "cs",
    "co": "co",
    "aa": "aa",
    "bk": "bk",
    "ar": "ar",
    "cc": "cc",
    "aap": "aa",
    "arp": "ar"
})


def get_label_from_raw_tag(raw_tag: str) -> str:
    return RAW_TAG_TO_LABEL.get(raw_tag, "other")


# AMI dialogue-act types (task D1) : the 15 leaf types of the AMI ontology (ontologies/da-types.xml) ,
# named by the ontology's short "name" , in ontology order. No catch-all class : all 15 are scored.
AMI_DA_LABELS: Final[tuple[str, ...]] = (
    "bck", "stl", "fra",                            # minor : Backchannel , Stall , Fragment
    "inf", "sug", "ass",                            # task : Inform , Suggest , Assess
    "el.inf", "el.sug", "el.ass", "el.und",         # elicit : -Inform , -Offer-Or-Suggestion , -Assessment , -Comment-Understanding
    "off", "und", "be.pos", "be.neg", "oth",        # other : Offer , Comment-About-Understanding , Be-Positive , Be-Negative , Other
)

AMI_DA_TARGET_LABELS: Final[tuple[str, ...]] = AMI_DA_LABELS

# ontology id (the da-aspect pointer of a <dact>) -> label
AMI_DA_TYPE_TO_LABEL: Final = MappingProxyType({
    "ami_da_1": "bck",
    "ami_da_2": "stl",
    "ami_da_3": "fra",
    "ami_da_4": "inf",
    "ami_da_6": "sug",
    "ami_da_9": "ass",
    "ami_da_5": "el.inf",
    "ami_da_8": "el.sug",
    "ami_da_11": "el.ass",
    "ami_da_13": "el.und",
    "ami_da_7": "off",
    "ami_da_12": "und",
    "ami_da_14": "be.pos",
    "ami_da_15": "be.neg",
    "ami_da_16": "oth",
})
