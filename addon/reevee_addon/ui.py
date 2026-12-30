# SPDX-License-Identifier: GPL-3.0-or-later
"""Settings, panels, and "Check This Scene"."""
import textwrap
import threading

import bpy

from . import job, system

VIDEOS = "https://www.youtube.com/@reevee-yt"
SOURCE = "https://github.com/Lacuno/reevee"                                                    # the address of the source and help page; empty: no button

# EEVEE's panels whose settings Reevee reads; those for all engines are taken by their mark BLENDER_RENDER
EEVEE_PANELS = {
    "DATA_PT_EEVEE_light", "NODE_DATA_PT_EEVEE_light", "DATA_PT_camera_dof", "DATA_PT_camera_dof_aperture", "EEVEE_MATERIAL_PT_context_material",
    "EEVEE_MATERIAL_PT_surface", "EEVEE_MATERIAL_PT_displacement", "EEVEE_MATERIAL_PT_settings", "EEVEE_MATERIAL_PT_settings_surface",
    "EEVEE_WORLD_PT_surface", "EEVEE_WORLD_PT_settings", "EEVEE_WORLD_PT_sun", "EEVEE_WORLD_PT_sun_shadow", "MATERIAL_PT_preview",
    "RENDER_PT_eevee_motion_blur",
}


class ReeveeSettings(bpy.types.PropertyGroup):
    samples: bpy.props.IntProperty(name="Samples", description="Samples per pixel. More give smoother edges, blur and soft shadows", default=16, min=1, max=256)
    light_quality: bpy.props.EnumProperty(name="Light Quality", description="How carefully the light in shaded places is computed", default="NORMAL", items=(
        ("DRAFT", "Draft", "64 rays and 2 bounces: for a quick look"),
        ("NORMAL", "Normal", "256 rays and 3 bounces"),
        ("HIGH", "High", "1024 rays and 6 bounces: brighter rooms, less blotchy light, slower")))
    sky_sun: bpy.props.BoolProperty(name="Sun of the Sky Texture", description="Let the sun disc of a Sky Texture shine, as Cycles does. Off: as EEVEE does", default=True)
    faster_animation: bpy.props.BoolProperty(name="Faster Animation (experimental)", default=False, description="Draw some frames in full and take from them what stays the same "
                                             "in the frames between. If you change the colours strongly afterwards, the normal way suits better. Moving things behind several panes or a half clear surface, and mirror images seen "
                                             "through glass, can lose pieces. Stills are always drawn in full")
    quicker_light: bpy.props.BoolProperty(name="Faster Light for Moving Things", default=False, description="For animations in which large things move: work out the light everywhere less often, and with fewer rays. "
                                          "Slightly rougher: light on walls and wood can look a little more mottled. Stills are not changed")


class REEVEE_OT_check(bpy.types.Operator):
    """Prepare the current frame without rendering it and list what will look different"""
    bl_idname = "reevee.check_scene"
    bl_label = "Check This Scene"

    _timer = None

    @classmethod
    def poll(cls, context):
        return not bpy.app.is_job_running("RENDER")

    def begin(self, context):
        wrong = system.problem()
        if wrong:
            self.report({"ERROR"}, wrong)
            return False
        sc = context.scene
        self.job, self.halt, self.result = job.Job(sc, context.view_layer.name, [sc.frame_current], 1), False, []
        return True

    def work(self):
        try:
            self.job.export(lambda: self.halt, lambda *_: None)
            self.result.append(None)
        except job.Stopped:
            self.result.append("")
        except job.Failed as e:
            self.result.append(str(e))
        except Exception as e:                                 # noqa: BLE001
            job.last_log[0] = repr(e)
            self.result.append("The scene could not be checked. 'Show Details' in the Reevee panel says more.")

    def finish(self):
        self.job.close()
        if self.result[0]:
            self.report({"ERROR"}, self.result[0])
        return {"CANCELLED"} if self.result[0] is not None else {"FINISHED"}

    def execute(self, context):
        if not self.begin(context):
            return {"CANCELLED"}
        self.work()
        return self.finish()

    def invoke(self, context, _event):
        if not self.begin(context):
            return {"CANCELLED"}
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.1, window=context.window)
        wm.modal_handler_add(self)
        context.workspace.status_text_set("Reevee checks the scene. Esc stops it")
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "ESC":
            self.halt = True
        if event.type == "TIMER" and not self.thread.is_alive():
            context.window_manager.event_timer_remove(self._timer)
            context.workspace.status_text_set(None)
            for a in context.screen.areas:
                a.tag_redraw()
            return self.finish()
        return {"PASS_THROUGH"}


class REEVEE_OT_details(bpy.types.Operator):
    """Put the messages of the last failed render into a text in the Text Editor"""
    bl_idname = "reevee.show_details"
    bl_label = "Show Details"

    def execute(self, _context):
        t = bpy.data.texts.get("Reevee details") or bpy.data.texts.new("Reevee details")
        t.clear()
        t.write(job.last_log[0])
        self.report({"INFO"}, "See the text 'Reevee details' in the Text Editor")
        return {"FINISHED"}


class Panel:
    bl_space_type, bl_region_type, bl_context = "PROPERTIES", "WINDOW", "render"
    COMPAT_ENGINES = {"REEVEE"}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES


def paragraph(layout, context, text, icon="NONE"):
    width = max(24, int((context.region.width if context.region else 400) / (7 * context.preferences.system.ui_scale)))
    col = layout.column(align=True)
    for i, x in enumerate(textwrap.wrap(text, width)):
        col.label(text=x, icon=icon if i == 0 else "BLANK1" if icon != "NONE" else "NONE")


class RENDER_PT_reevee(Panel, bpy.types.Panel):
    bl_label = "Reevee"

    def draw(self, context):
        layout, s = self.layout, context.scene.reevee
        layout.use_property_split = True
        wrong = system.problem()
        if wrong:
            paragraph(layout, context, wrong, "ERROR")
        layout.prop(s, "samples")
        layout.prop(s, "light_quality")
        layout.prop(s, "sky_sun")
        layout.prop(s, "quicker_light")
        layout.prop(s, "faster_animation")
        if s.faster_animation and s.samples != job.TWEEN_SAMPLES:
            paragraph(layout, context, f"Faster Animation works with {job.TWEEN_SAMPLES} samples only: every frame is drawn in full now.", "INFO")
        if job.last_log[0]:
            layout.operator("reevee.show_details", icon="TEXT")


class RENDER_PT_reevee_report(Panel, bpy.types.Panel):
    bl_label = "What Reevee Does Not Support in This Scene"

    def draw(self, context):
        layout, lines = self.layout, job.reports.get(context.scene.name)
        if lines is None:
            paragraph(layout, context, "Not checked yet. A render checks the scene as well.")
        elif not lines:
            paragraph(layout, context, "Nothing known. State of the last check or render.", "CHECKMARK")
        else:
            for x in lines:
                paragraph(layout, context, x[0].upper() + x[1:], "DOT")
        layout.operator("reevee.check_scene", icon="VIEWZOOM")


class RENDER_PT_reevee_links(Panel, bpy.types.Panel):
    """Two links at the bottom. The browser opens them, and only on a click: the add-on itself never goes online."""
    bl_label = ""
    bl_options = {"HIDE_HEADER"}
    bl_parent_id = "RENDER_PT_reevee"
    bl_order = 100

    def draw(self, _context):
        row = self.layout.row()
        for text, address in (("Reevee on YouTube", VIDEOS), ("Source and help", SOURCE)):
            if address:
                row.operator("wm.url_open", text=text, emboss=False, icon="URL").url = address


CLASSES = (ReeveeSettings, REEVEE_OT_check, REEVEE_OT_details, RENDER_PT_reevee, RENDER_PT_reevee_report, RENDER_PT_reevee_links)


def shared_panels():
    todo = list(bpy.types.Panel.__subclasses__())
    while todo:
        c = todo.pop()
        todo += c.__subclasses__()
        e = getattr(c, "COMPAT_ENGINES", None)
        if isinstance(e, set) and ("BLENDER_RENDER" in e or c.__name__ in EEVEE_PANELS):
            yield c


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.reevee = bpy.props.PointerProperty(type=ReeveeSettings)
    for c in shared_panels():
        c.COMPAT_ENGINES.add("REEVEE")


def unregister():
    for c in shared_panels():
        c.COMPAT_ENGINES.discard("REEVEE")
    del bpy.types.Scene.reevee
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
