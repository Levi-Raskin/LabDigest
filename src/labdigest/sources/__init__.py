"""Paper sources. Titles, abstracts and metadata only; every response is untrusted text."""
from __future__ import annotations

import datetime as dt
import re
import xml.etree.ElementTree as ET

MAX_XML_BYTES = 60_000_000


def parse_xml(content: bytes) -> ET.Element:
    """Parse XML from the network. Refuses entity declarations (entity-expansion attacks).

    A DOCTYPE with an external PUBLIC id (PubMed sends one) is fine: expat never fetches it.
    """
    if len(content) > MAX_XML_BYTES:
        raise ValueError("XML response is too large")
    if re.search(rb"<!ENTITY", content, re.I):
        raise ValueError("XML with entity declarations is refused")
    return ET.fromstring(content)


def parse_date(s: str | None) -> dt.date | None:
    if not s:
        return None
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s)
    if not m:
        return None
    try:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
