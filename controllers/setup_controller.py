from collections.abc import Callable, Sequence
from dataclasses import replace
from threading import BoundedSemaphore
from typing import Protocol

import numpy as np
import trimesh

from controllers.nonplanar_controller import NonplanarController, NonplanarViewPort
from models import (
    DEFAULT_MACHINE_CONFIG,
    AppState,
    MachineConfig,
    PlaneSnapshot,
    SlicingSettings,
)
from services.auto_planes import (
    AutoPlaneConfig,
    AutoPlaneSelector,
    overhang_preview_mesh,
    quaternion_from_z_to,
)
from services.machine_config_io import (
    load_machine_config,
    save_machine_config,
)
from services.model_tools import (
    load_uploaded_model,
    model_center,
    model_frame_position,
    model_within_build_volume,
    model_wxyz,
    transformed_model,
    validate_upload,
)
from services.nonplanar_gcode import map_gcode_to_original
from services.project_io import load_scene, save_scene
from services.session_workspace import SessionWorkspace
from services.slicing import Slicer
from services.slicing_config import write_slicing_config


class SetupViewPort(NonplanarViewPort, Protocol):
    def update_slicing_settings(self, settings: SlicingSettings) -> None: ...

    def mount(self, state: AppState) -> None: ...

    def unmount(self) -> None: ...

    def set_status(self, message: str) -> None: ...

    def set_slice_progress(
        self,
        progress: float | None,
        message: str | None = None,
    ) -> None: ...

    def show_machine_config(self, config: MachineConfig) -> None: ...

    def set_slice_enabled(self, enabled: bool) -> None: ...

    def show_preview_progress(self) -> None: ...

    def set_slicing_mode(self, mode: str) -> None: ...

    def show_mesh(
        self,
        mesh: trimesh.Trimesh,
        center: np.ndarray,
        position: np.ndarray,
        wxyz: np.ndarray,
    ) -> None: ...

    def clear_model_scene(self) -> None: ...

    def show_overhang_faces(
        self,
        mesh: trimesh.Trimesh,
        overhang_mask: np.ndarray,
    ) -> None: ...

    def set_model_out_of_bounds(self, out_of_bounds: bool) -> None: ...

    def set_model_controls_enabled(self, enabled: bool) -> None: ...

    def update_model_placement(
        self,
        xy_position: tuple[float, float],
        z_degrees: float,
        position: np.ndarray,
        wxyz: np.ndarray,
    ) -> None: ...

    def replace_planes(self, planes: list[PlaneSnapshot]) -> None: ...

    def add_plane(self, plane: PlaneSnapshot) -> None: ...

    def remove_plane(self, plane_id: int) -> None: ...

    def set_plane_pose(
        self,
        plane_id: int,
        position: np.ndarray,
        wxyz: np.ndarray,
    ) -> None: ...

    def set_debug_mode_value(self, enabled: bool) -> None: ...


class SetupController:
    def __init__(
        self,
        state: AppState,
        slicer: Slicer,
        view: SetupViewPort,
        show_preview: Callable[[], None],
        workspace: SessionWorkspace,
        slicing_slots: BoundedSemaphore,
        persist_machine_config: Callable[[MachineConfig], None],
        persist_slicing_settings: Callable[[SlicingSettings], None] = lambda settings: (
            None
        ),
    ) -> None:
        self.state = state
        self.slicer = slicer
        self.view = view
        self.show_preview = show_preview
        self.workspace = workspace
        self.upload_dir = workspace.path / "uploads"
        self.slicing_slots = slicing_slots
        self.persist_machine_config = persist_machine_config
        self.persist_slicing_settings = persist_slicing_settings
        self.is_slicing = False
        self.overhang_threshold_degrees = AutoPlaneConfig().overhang_threshold_degrees
        self.next_plane_id = (
            max((plane.plane_id for plane in state.plane_snapshots), default=-1) + 1
        )
        self.nonplanar: NonplanarController = NonplanarController(state, view)

    def mount(self) -> None:
        self.view.mount(self.state)
        self.view.set_slicing_mode(self.state.slicing_mode)
        self.view.replace_planes(self.state.plane_snapshots)
        self.nonplanar.mount()
        if self.state.current_model is not None:
            self._show_current_model()
            self.view.set_status(f"Loaded {self.state.current_model[1]}")

    def unmount(self) -> None:
        self.view.unmount()

    def handle_upload(self, name: str, content: bytes) -> None:
        try:
            _, extension = validate_upload(name, content)
            if extension == ".pentos":
                self._load_scene_state(load_scene(content))
                return

            mesh, source_name = load_uploaded_model(name, content, self.upload_dir)
            self.state.current_model = (mesh, source_name)
            self.state.model_xy_position = self.state.machine_config.build_plate_center[
                :2
            ]
            self.state.model_z_degrees = 0.0
            self.state.gcode_path = None
            self._show_current_model()
            self.view.set_status(f"Loaded {source_name}")
        except Exception as exc:
            self.view.set_status(f"Failed to load {name}: {exc}")
            print(f"Failed to load {name}: {exc}")

    def import_machine_config(self, content: bytes) -> None:
        try:
            self._apply_machine_config(load_machine_config(content))
            self.view.set_status(f"Loaded machine {self.state.machine_config.name}")
        except Exception as exc:
            self.view.set_status(f"Failed to load machine configuration: {exc}")

    def export_machine_config(self) -> tuple[str, bytes]:
        self.view.set_status(f"Exported machine {self.state.machine_config.name}")
        return (
            "pentos_machine.pentos-machine.json",
            save_machine_config(self.state.machine_config),
        )

    def reset_machine_config(self) -> None:
        self._apply_machine_config(DEFAULT_MACHINE_CONFIG)
        self.view.set_status("Reset machine configuration")

    def set_model_placement(
        self,
        xy_position: Sequence[float] | None = None,
        z_degrees: float | None = None,
    ) -> None:
        if self.state.current_model is None:
            return

        mesh, _ = self.state.current_model
        if xy_position is not None:
            self.state.model_xy_position = (xy_position[0], xy_position[1])
        if z_degrees is not None:
            self.state.model_z_degrees = z_degrees

        self.view.update_model_placement(
            self.state.model_xy_position,
            self.state.model_z_degrees,
            model_frame_position(self.state, mesh),
            model_wxyz(self.state),
        )
        self._refresh_model_bounds()
        self.refresh_overhang_preview()

    def reset_model_placement(self) -> None:
        self.set_model_placement(
            self.state.machine_config.build_plate_center[:2],
            0.0,
        )

    def add_plane(
        self,
        position: np.ndarray | None = None,
        wxyz: np.ndarray | None = None,
    ) -> None:
        plane = PlaneSnapshot(
            position=np.zeros(3) if position is None else np.array(position),
            wxyz=(
                np.array([1.0, 0.0, 0.0, 0.0])
                if wxyz is None
                else self._normalize_quaternion(wxyz)
            ),
            plane_id=self._allocate_plane_id(),
        )
        self.state.plane_snapshots.append(plane)
        self.view.add_plane(plane)
        self.refresh_overhang_preview()

    def update_plane(
        self,
        plane_id: int,
        position: np.ndarray,
        wxyz: np.ndarray,
    ) -> None:
        plane = self._find_plane(plane_id)
        plane.position = np.array(position)
        plane.wxyz = self._normalize_quaternion(wxyz)
        self.refresh_overhang_preview()

    def remove_plane(self, plane_id: int) -> None:
        self.state.plane_snapshots = [
            plane for plane in self.state.plane_snapshots if plane.plane_id != plane_id
        ]
        self.view.remove_plane(plane_id)
        self.refresh_overhang_preview()

    def snap_plane_to_face(
        self,
        plane_id: int,
        ray_origin: np.ndarray,
        ray_direction: np.ndarray,
    ) -> bool:
        model = transformed_model(self.state)
        if model is None:
            return False

        plane = self._find_plane(plane_id)
        mesh, _ = model
        locations, _, face_indices = mesh.ray.intersects_location(
            [ray_origin], [ray_direction]
        )
        if len(locations) == 0:
            return False

        hit_index = int(np.linalg.norm(locations - ray_origin, axis=1).argmin())
        plane.position = locations[hit_index]
        plane.wxyz = quaternion_from_z_to(mesh.face_normals[face_indices[hit_index]])
        self.view.set_plane_pose(plane_id, plane.position, plane.wxyz)
        self.refresh_overhang_preview()
        return True

    def set_debug_mode(self, enabled: bool) -> None:
        self.state.debug_mode = enabled

    def set_slicing_mode(self, mode: str) -> None:
        if mode not in {"multiplanar", "nonplanar"}:
            raise ValueError(f"Unknown slicing mode: {mode}")
        self.state.slicing_mode = mode
        self.view.set_slicing_mode(mode)

    def refresh_overhang_preview(self) -> None:
        model = transformed_model(self.state)
        if model is None:
            return

        mesh, _ = model
        preview_mesh, overhang_mask = overhang_preview_mesh(
            mesh,
            self.state.plane_snapshots,
            self.overhang_threshold_degrees,
        )
        self.view.show_overhang_faces(preview_mesh, overhang_mask)

    def select_auto_planes(self, max_planes: int) -> None:
        model = transformed_model(self.state)
        if model is None:
            self.view.set_status("Load a model before selecting planes")
            return

        mesh, _ = model
        self.view.set_status("Selecting auto planes...")
        try:
            selector = AutoPlaneSelector(AutoPlaneConfig(max_planes=max_planes))
            candidates = selector.select(mesh)
        except Exception as exc:
            self.view.set_status(f"Auto plane selection failed: {exc}")
            print(f"Auto plane selection failed: {exc}")
            return

        self.state.plane_snapshots = [
            PlaneSnapshot(
                position=np.array(candidate.position),
                wxyz=np.array(candidate.wxyz),
                plane_id=self._allocate_plane_id(),
            )
            for candidate in candidates
        ]
        self.view.replace_planes(self.state.plane_snapshots)
        self.refresh_overhang_preview()

        if not candidates:
            self.view.set_status(
                "Auto Planes: no split beat baseline; flat slicing is available"
            )
        else:
            self.view.set_status(f"Auto Planes: selected {len(candidates)} plane(s)")

    def export_scene(self) -> tuple[str, bytes] | None:
        self.view.set_status("Exporting scene")
        try:
            scene_bytes = save_scene(self.state)
        except Exception as exc:
            self.view.set_status(f"Scene export failed: {exc}")
            return None

        filename = "pentos_scene.pentos"
        if self.state.current_model is not None:
            filename = self.state.current_model[1] + ".pentos"

        self.view.set_status(f"Exported {filename}")
        return filename, scene_bytes

    def set_slicing_settings(self, settings: SlicingSettings) -> None:
        if self.is_slicing or settings == self.state.slicing_settings:
            return
        self.state.slicing_settings = settings
        self.state.gcode_path = None
        self.view.update_slicing_settings(settings)
        self.persist_slicing_settings(settings)

    def slice_model(self) -> None:
        if self.is_slicing:
            return
        model = transformed_model(self.state)
        if model is None:
            self.view.set_status("Load a model before slicing")
            return

        mesh, source_name = model
        settings = self.state.slicing_settings
        if not self.state.supports_available and settings.print.support_material:
            print_settings = replace(settings.print, support_material=False)
            settings = replace(settings, print=print_settings)
        self.is_slicing = True
        self.view.set_slice_enabled(False)
        self.view.set_slice_progress(0.0, "Preparing slice...")
        try:
            with self.workspace.active_job():
                if not self.slicing_slots.acquire(blocking=False):
                    self.view.set_status("Server is busy slicing other models")
                    return
                try:
                    config_path = write_slicing_config(
                        settings, self.workspace.path / "temp" / "slicing_config.ini"
                    )
                    if self.state.slicing_mode == "nonplanar":
                        self.view.set_slice_progress(0.05, "Deforming model...")
                        deformed, volume, source_name = self.nonplanar.deformed_mesh()
                        planar_path = self.slicer.slice(
                            deformed,
                            [],
                            f"{source_name}_deformed",
                            config_path=config_path,
                            progress=lambda value, message: (
                                self.view.set_slice_progress(
                                    0.2 + 0.6 * value,
                                    message,
                                )
                            ),
                        )
                        self.view.set_slice_progress(
                            0.85,
                            "Inverse-mapping G-code...",
                        )
                        output_path = planar_path.with_name(
                            f"{source_name}_mapped.gcode"
                        )
                        output_path.write_text(
                            f"; {volume.guide_fit_summary}\n"
                            + map_gcode_to_original(
                                planar_path.read_text(),
                                volume,
                                machine_config=self.state.machine_config,
                            )
                        )
                    else:
                        if self.state.debug_mode:
                            output_path = self.slicer.debug_transition_check(
                                mesh,
                                self.state.plane_snapshots,
                                source_name,
                                config_path=config_path,
                                progress=self.view.set_slice_progress,
                            )
                        else:
                            output_path = self.slicer.slice(
                                mesh,
                                self.state.plane_snapshots,
                                source_name,
                                config_path=config_path,
                                progress=self.view.set_slice_progress,
                            )
                finally:
                    self.slicing_slots.release()

                self.state.gcode_path = output_path
                try:
                    self.view.show_preview_progress()
                    self.show_preview()
                except Exception as exc:
                    self.view.set_status(f"Failed to generate preview: {exc}")
        except Exception as exc:
            self.view.set_status(f"Failed to slice: {exc}")
            print(f"Failed to slice: {exc}")
            return
        finally:
            self.is_slicing = False
            self.view.set_slice_enabled(True)
            self.view.set_slice_progress(None)

    def _load_scene_state(self, loaded_state: AppState) -> None:
        self.state.slicing_settings = loaded_state.slicing_settings
        self.view.update_slicing_settings(self.state.slicing_settings)
        self.persist_slicing_settings(self.state.slicing_settings)
        self.state.current_model = loaded_state.current_model
        self.state.model_xy_position = loaded_state.model_xy_position
        self.state.model_z_degrees = loaded_state.model_z_degrees
        self.state.plane_snapshots = loaded_state.plane_snapshots
        self.state.guide_surfaces = loaded_state.guide_surfaces
        self.state.slicing_mode = loaded_state.slicing_mode
        self.state.gcode_path = None
        self.state.debug_mode = loaded_state.debug_mode
        self.next_plane_id = (
            max(
                (plane.plane_id for plane in self.state.plane_snapshots),
                default=-1,
            )
            + 1
        )

        self.nonplanar.next_guide_id = (
            max(
                (guide.guide_id for guide in self.state.guide_surfaces),
                default=-1,
            )
            + 1
        )

        self.view.clear_model_scene()
        self.view.replace_planes(self.state.plane_snapshots)
        self.view.replace_guide_surfaces(self.state.guide_surfaces)
        self.view.set_slicing_mode(self.state.slicing_mode)
        self.view.set_debug_mode_value(self.state.debug_mode)

        if self.state.current_model is not None:
            self._show_current_model()
            self.view.set_status(f"Loaded scene {self.state.current_model[1]}")

    def _apply_machine_config(self, config: MachineConfig) -> None:
        self.state.machine_config = config
        self.state.model_xy_position = config.build_plate_center[:2]
        self.state.gcode_path = None
        self.slicer.machine_config = config
        self.view.show_machine_config(config)
        self.persist_machine_config(config)
        # Recenter the loaded model and check it against the new build volume.
        if self.state.current_model is not None:
            self._show_current_model()

    def _show_current_model(self) -> None:
        if self.state.current_model is None:
            return
        mesh, _ = self.state.current_model
        self.view.show_mesh(
            mesh,
            model_center(mesh),
            model_frame_position(self.state, mesh),
            model_wxyz(self.state),
        )
        self.view.set_model_controls_enabled(True)
        self.view.update_model_placement(
            self.state.model_xy_position,
            self.state.model_z_degrees,
            model_frame_position(self.state, mesh),
            model_wxyz(self.state),
        )
        self._refresh_model_bounds()

    def _refresh_model_bounds(self) -> None:
        model = transformed_model(self.state)
        if model is not None:
            self.view.set_model_out_of_bounds(
                not model_within_build_volume(
                    model[0],
                    self.state.machine_config.build_volume_mm,
                )
            )

    def _allocate_plane_id(self) -> int:
        plane_id = self.next_plane_id
        self.next_plane_id += 1
        return plane_id

    def _find_plane(self, plane_id: int) -> PlaneSnapshot:
        return next(
            plane for plane in self.state.plane_snapshots if plane.plane_id == plane_id
        )

    @staticmethod
    def _normalize_quaternion(wxyz: np.ndarray) -> np.ndarray:
        wxyz = np.array(wxyz, dtype=float)
        norm = np.linalg.norm(wxyz)
        if np.isclose(norm, 0.0):
            return np.array([1.0, 0.0, 0.0, 0.0])
        return wxyz / norm
