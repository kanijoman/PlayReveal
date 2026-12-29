"""Match documents as BasketLab's archive keeps them, with the fields that are read of them. The people are invented: the real
ones are private (#220). Numbers come wrapped as MongoDB exports them."""

from __future__ import annotations

import gzip
import hashlib
import json
from typing import Any
from urllib.parse import quote

LEAGUE = "LIGA_UNO_2026_2027_Liga_Regular_Único"
FBCYL_LEAGUE = "FBCYL_1ª_DIV_CADETE_FEM_-_FASE_PREVIA-GRUPO_A_G7249_2026_"


def _number(value: int) -> dict[str, str]:
    return {"$numberInt": str(value)}


def feb_document(code: int = 100, start: str = "03-10-2026 - 18:30") -> dict[str, Any]:
    clubs = [{"id": "11", "name": "CLUB NORTE   ", "pts": "88"}, {"id": "22", "name": "CLUB SUR", "pts": "71"}]
    players = [[{"id": "901", "no": "7", "name": "A. UNO"}, {"id": "902", "no": "00", "name": "B. DOS"}],
               [{"id": "903", "no": "", "name": "C. TRES"}]]
    return {"_id": _number(code), "HEADER": {"starttime": start, "TEAM": clubs},
            "BOXSCORE": {"TEAM": [{"id": club["id"], "PLAYER": of} for club, of in zip(clubs, players, strict=True)]},
            "PLAYBYPLAY": {"LINES": [{"num": "1", "quarter": "1", "time": "10:00", "action": "period"}]}}


def fbcyl_document(code: str = "6ac1", time: str = "Oct 3, 2026, 6:30:00\u202fPM") -> dict[str, Any]:
    def team(number: int, name: str, points: int) -> dict[str, Any]:
        return {"teamIdIntern": _number(number), "name": name, "data": {"score": _number(points)},
                "players": [{"uuid": f"u{number}", "actorId": _number(number), "dorsal": "9", "name": f"JUGADORA {number}"}]}
    return {"_id": code, "stats": {"time": time, "localId": _number(1), "visitId": _number(2),
                                   "teams": [team(1, "CLUB ESTE", 81), team(2, "CLUB OESTE", 50)]}}


class FakeArchive:
    """The archive as it answers through GitHub: `read(path)` gives a file. `asked` is what has been asked of it."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.asked: list[str] = []
        self.down = False
        self._documents: dict[str, list[dict[str, Any]]] = {}
        self.publish(LEAGUE, [feb_document(100), feb_document(101, "10-10-2026 - 20:00")])
        self.publish(FBCYL_LEAGUE, [fbcyl_document()])

    def publish(self, name: str, documents: list[dict[str, Any]]) -> None:
        self._documents[name] = documents
        listed = []
        for one, those in self._documents.items():
            content = gzip.compress("\n".join(json.dumps(doc, ensure_ascii=False) for doc in those).encode("utf-8"), mtime=0)
            file = f"{quote(one, safe='').replace('%', '~')}.jsonl.gz"
            self.files[file] = content
            listed.append({"name": one, "file": file, "games": len(those), "sha256": hashlib.sha256(content).hexdigest()})
        labels = {"_id": LEAGUE, "league": "FEB", "competition_label": "LIGA UNO", "season_label": "2026/2027",
                  "group_label": 'Liga Regular "Único"'}
        self.files["COLLECTION_META.jsonl.gz"] = gzip.compress(json.dumps(labels).encode("utf-8"), mtime=0)
        self.files["archive.json"] = json.dumps({"format": 1, "collections": listed}).encode("utf-8")

    def read(self, path: str) -> bytes:
        self.asked.append(path)
        if self.down:
            raise OSError("no network")
        return self.files[path]
