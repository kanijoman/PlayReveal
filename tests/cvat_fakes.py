"""A fake CVAT server for the scripts/cvat_bench.py tests (no network, no cvat-sdk)."""

from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path


class FakeTask:
    """A task that keeps the annotations uploaded to it and exports them as the real server does.

    The «CVAT for video 1.1» export carries the task name and numbers the tracks by position
    (0..N-1), renumbering them on every export: deleting a track shifts the ids after it (#125).
    Handing back the uploaded XML untouched would hide exactly that.
    """

    def __init__(self, task_id: int, name: str, size: int) -> None:
        self.id, self.name, self.size = task_id, name, size
        self.xml: str | None = None

    def import_annotations(self, format_name: str, filename: str) -> None:
        assert format_name == "CVAT 1.1"
        self.xml = Path(filename).read_text(encoding="utf-8")

    def delete_track(self, position: int) -> None:
        """What a person does in CVAT: delete the track at that position of the export."""
        root = ET.fromstring(self.xml or "")
        root.remove(list(root.iter("track"))[position])
        self.xml = ET.tostring(root, encoding="unicode")

    def export_dataset(self, format_name: str, filename: str, include_images: bool) -> None:
        assert format_name == "CVAT for video 1.1" and not include_images
        with zipfile.ZipFile(filename, "w") as zf:
            zf.writestr("annotations.xml", self._exported_xml())

    def _exported_xml(self) -> str:
        if self.xml is None:
            return ""
        root = ET.fromstring(self.xml)
        task = root.find("meta/task")
        if task is not None and task.find("name") is None:
            ET.SubElement(task, "name").text = self.name
        for position, track in enumerate(root.iter("track")):
            track.set("id", str(position))
        return ET.tostring(root, encoding="unicode")

    def get_labels(self) -> list:
        """Created with the current labels: nothing to update."""
        return []

    def get_annotations(self):
        has = self.xml is not None and "<track" in self.xml
        return type("Labeled", (), {"tracks": [1] if has else [], "shapes": [], "tags": []})()


class FakeTasks:
    def __init__(self) -> None:
        self.items: list[FakeTask] = []
        self.created: list[dict] = []

    def list(self) -> list[FakeTask]:
        return list(self.items)

    def create_from_data(self, spec: dict, resources: list[str], **kwargs) -> FakeTask:
        self.created.append({"spec": spec, "resources": resources})
        task = FakeTask(len(self.items) + 1, spec["name"], 6)
        self.items.append(task)
        return task


class FakeClient:
    def __init__(self) -> None:
        self.tasks = FakeTasks()

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None
