"""Crash Catcher enclosure: parametric CadQuery model.

Exports (into this folder):
  crash_catcher_base.step / .stl      the box
  crash_catcher_lid.step / .stl       the lid (STL is flipped for printing)
  crash_catcher_assembly.step         base + lid + simple stand-in boards, for Onshape

Run:  python enclosure.py      (needs: pip install cadquery)

All sizes in millimetres. Component dimensions come from the manufacturers'
mechanical drawings; check the marked ones against your own parts with
calipers before printing.

Layout (top view, Y up):
          FRONT (camera, faces the driver)
   +------------------------------------+
   |  IMU   [tripod nut]   buzzer  LED   |   <- strip in front of the Pi
   |------------------------------------|
   |            Raspberry Pi 5          |== USB / Ethernet (right wall)
   |      (AI HAT+ stacked on top)       |
   +------------------------------------+
     BACK: USB-C power + 2x micro HDMI
"""

import os

import cadquery as cq

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- parameters
WALL = 2.4            # wall, floor and lid thickness
L, W, H = 86.5, 78.0, 46.0   # interior length (X), width (Y), height (Z above floor)
FLOOR_Z = WALL        # top surface of the floor
RIM_Z = WALL + H      # top edge of the box walls
CORNER_R = 3.0        # outside corner radius (vertical edges)

# Raspberry Pi 5 (85 x 56 mm, M2.5 holes on a 58 x 49 mm pattern)
PI_X0, PI_Y0 = 1.5, 0.6      # board corner inside the box; right edge meets the wall
PI_L, PI_W, PI_T = 85.0, 56.0, 1.6
PI_HOLES = [(3.5, 3.5), (61.5, 3.5), (3.5, 52.5), (61.5, 52.5)]
STANDOFF_H, STANDOFF_OD, M25_PILOT = 5.0, 6.0, 2.2
PCB_Z = FLOOR_Z + STANDOFF_H             # bottom of the Pi board
PCB_TOP = PCB_Z + PI_T

# Ports along the Pi's back edge (centre X measured from the board corner)  [verify]
USBC_X, HDMI0_X, HDMI1_X = 11.2, 25.8, 39.2
PORT_Z = PCB_TOP + 1.6                   # port centre height

# Camera Module 3 Wide: 25 x 24 mm board, M2 holes 21 x 12.5 mm   [verify lens position]
CAM_W, CAM_H = 25.0, 24.0
CAM_HOLE_DX, CAM_HOLE_TOP, CAM_HOLE_BOT = 10.5, 2.0, 14.5   # from board centre / top edge
CAM_LENS_FROM_TOP = 9.46
CAM_LENS_Z = FLOOR_Z + 30.0              # lens centre height
CAM_X = L / 2
CAM_STANDOFF = 3.0                       # board sits this far from the wall
CAM_TOP_Z = CAM_LENS_Z + CAM_LENS_FROM_TOP

# GY-521 (MPU-6050) module: 21 x 16 mm, two M3 holes 15.24 mm apart   [verify]
IMU_X, IMU_Y = 20.0, 73.5                # centre of the two mounting holes
IMU_HOLE_DX = 15.24 / 2
IMU_BOSS_H = 4.0

# 1/4"-20 tripod nut (7/16" = 11.1 mm across flats), dropped in from inside
NUT_X, NUT_Y = L / 2, 67.0
NUT_AF, NUT_DEPTH, TRIPOD_HOLE = 11.5, 5.6, 6.6
NUT_BOSS_OD, NUT_BOSS_TOP = 18.0, FLOOR_Z + 8.0

# Lid screws (M3) in the two front corners
FRONT_BOSSES = [(4.5, W - 4.5), (L - 4.5, W - 4.5)]
FRONT_BOSS_OD, M3_PILOT = 9.0, 2.5

# Lid
LIP_DEPTH, LIP_T, LIP_GAP = 3.0, 1.6, 0.3
TABS_X = [20.0, 66.0]                    # hooks into slots in the back wall
TAB_W, TAB_Z0, TAB_Z1 = 10.0, RIM_Z - 4.0, RIM_Z - 2.4
LED_XY = (62.0, 64.0)
LED_HOLE = 5.1                           # press fit for a 5 mm LED
BUZZER_XY = (72.0, 64.0)
BUZZER_ID, BUZZER_RING_H = 12.4, 4.0


def box(x0, y0, z0, x1, y1, z1):
    """Axis-aligned box from two corners."""
    return (cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False)
            .translate((x0, y0, z0)))


def cyl(x, y, z0, h, d):
    return cq.Workplane("XY").circle(d / 2).extrude(h).translate((x, y, z0))


def rounded_slot(plane, cx, cy, w, h, depth, offset):
    """Rounded rectangular cut through a wall. plane: 'XZ' (back/front) or 'YZ' (sides)."""
    wp = cq.Workplane(plane, origin=offset).center(cx, cy)
    return wp.slot2D(max(w, h), min(w, h), 0 if w >= h else 90).extrude(depth)


# ---------------------------------------------------------------- base
def make_base():
    outer = (cq.Workplane("XY").box(L + 2 * WALL, W + 2 * WALL, RIM_Z, centered=False)
             .translate((-WALL, -WALL, 0)).edges("|Z").fillet(CORNER_R))
    base = outer.cut(box(0, 0, FLOOR_Z, L, W, RIM_Z + 1))

    # Pi standoffs
    for hx, hy in PI_HOLES:
        x, y = PI_X0 + hx, PI_Y0 + hy
        base = base.union(cyl(x, y, FLOOR_Z, STANDOFF_H, STANDOFF_OD))
        base = base.cut(cyl(x, y, FLOOR_Z - 1.0, STANDOFF_H + 1.0, M25_PILOT))

    # Front corner bosses for the lid screws
    for x, y in FRONT_BOSSES:
        base = base.union(cyl(x, y, FLOOR_Z, H, FRONT_BOSS_OD))
        base = base.cut(cyl(x, y, RIM_Z - 12.0, 12.1, M3_PILOT))

    # IMU bosses (M3 self-tapping)
    for dx in (-IMU_HOLE_DX, IMU_HOLE_DX):
        base = base.union(cyl(IMU_X + dx, IMU_Y, FLOOR_Z, IMU_BOSS_H, 5.5))
        base = base.cut(cyl(IMU_X + dx, IMU_Y, FLOOR_Z, IMU_BOSS_H + 0.1, M3_PILOT))

    # Tripod nut boss: hex pocket from the top, clearance hole through the floor
    base = base.union(cyl(NUT_X, NUT_Y, FLOOR_Z, NUT_BOSS_TOP - FLOOR_Z, NUT_BOSS_OD))
    hex_pocket = (cq.Workplane("XY").polygon(6, NUT_AF / 0.8660254)
                  .extrude(NUT_DEPTH + 0.1)
                  .translate((NUT_X, NUT_Y, NUT_BOSS_TOP - NUT_DEPTH)))
    base = base.cut(hex_pocket).cut(cyl(NUT_X, NUT_Y, -0.1, NUT_BOSS_TOP, TRIPOD_HOLE))

    # Back wall (y = 0): USB-C power and two micro HDMI
    back = (0, -WALL - 0.5, 0)
    for px, w, h in ((USBC_X, 13.0, 8.0), (HDMI0_X, 11.5, 7.5), (HDMI1_X, 11.5, 7.5)):
        base = base.cut(rounded_slot("XZ", PI_X0 + px, PORT_Z, w, h, -(WALL + 1.0), back))
    # Back wall slots for the lid hooks
    for tx in TABS_X:
        base = base.cut(box(tx - TAB_W / 2 - 0.3, -WALL - 0.5, TAB_Z0 - 0.4,
                            tx + TAB_W / 2 + 0.3, 0.1, TAB_Z1 + 0.4))

    # Right wall (x = L): USB and Ethernet stack
    base = base.cut(box(L - 0.1, PI_Y0 + 1.0, PCB_TOP - 0.5,
                        L + WALL + 0.5, PI_Y0 + PI_W - 1.0, PCB_TOP + 17.0))

    # Left wall (x = 0): microSD access under the board, plus vent slots
    base = base.cut(box(-WALL - 0.5, PI_Y0 + 28.0 - 8.0, PCB_Z - 3.5,
                        0.1, PI_Y0 + 28.0 + 8.0, PCB_Z + 1.0))
    for i in range(5):
        y = 18.0 + i * 7.0
        base = base.cut(rounded_slot("YZ", y, FLOOR_Z + 32.0, 2.5, 14.0,
                                     WALL + 1.0, (-WALL - 0.5, 0, 0)))

    # Front wall (y = W): camera lens hole, flared so the wide lens isn't blocked
    lens = (cq.Workplane("XZ", origin=(0, W - 0.1, 0)).center(CAM_X, CAM_LENS_Z)
            .circle(7.0).workplane(offset=-(WALL + 0.2)).circle(10.0).loft())
    base = base.cut(lens)
    # Camera standoffs (M2 self-tapping) sticking out from the inside of the front wall
    for dx in (-CAM_HOLE_DX, CAM_HOLE_DX):
        for dz in (CAM_HOLE_TOP, CAM_HOLE_BOT):
            z = CAM_TOP_Z - dz
            post = (cq.Workplane("XZ", origin=(0, W, 0)).center(CAM_X + dx, z)
                    .circle(2.25).extrude(CAM_STANDOFF))
            pilot = (cq.Workplane("XZ", origin=(0, W, 0)).center(CAM_X + dx, z)
                     .circle(0.85).extrude(CAM_STANDOFF + 0.1))
            base = base.union(post).cut(pilot)
    return base


# ---------------------------------------------------------------- lid
def make_lid():
    lid = (cq.Workplane("XY").box(L + 2 * WALL, W + 2 * WALL, WALL, centered=False)
           .translate((-WALL, -WALL, RIM_Z)).edges("|Z").fillet(CORNER_R))

    # Locating lip that drops inside the walls
    g = LIP_GAP
    lip = box(g, g, RIM_Z - LIP_DEPTH, L - g, W - g, RIM_Z).cut(
        box(g + LIP_T, g + LIP_T, RIM_Z - LIP_DEPTH - 1, L - g - LIP_T, W - g - LIP_T, RIM_Z))
    for x, y in FRONT_BOSSES:  # clear the corner bosses
        lip = lip.cut(cyl(x, y, RIM_Z - LIP_DEPTH - 1, LIP_DEPTH + 1, FRONT_BOSS_OD + 0.8))
    lid = lid.union(lip)

    # Hooks at the back that slide into the wall slots
    for tx in TABS_X:
        lid = lid.union(box(tx - TAB_W / 2, g, TAB_Z0, tx + TAB_W / 2, g + LIP_T, RIM_Z))
        lid = lid.union(box(tx - TAB_W / 2, -WALL + 0.6, TAB_Z0, tx + TAB_W / 2, g, TAB_Z1))

    # Countersunk M3 screw holes over the front bosses
    for x, y in FRONT_BOSSES:
        lid = lid.cut(cyl(x, y, RIM_Z - 1, WALL + 2, 3.4))
        lid = lid.cut(cq.Workplane("XY", origin=(x, y, RIM_Z + WALL - 1.6))
                      .circle(1.7).workplane(offset=1.7).circle(3.4).loft())

    # LED hole and buzzer: holding ring underneath, sound holes on top
    lid = lid.cut(cyl(*LED_XY, RIM_Z - 1, WALL + 2, LED_HOLE))
    bx, by = BUZZER_XY
    ring = cyl(bx, by, RIM_Z - BUZZER_RING_H, BUZZER_RING_H, BUZZER_ID + 2.6).cut(
        cyl(bx, by, RIM_Z - BUZZER_RING_H - 1, BUZZER_RING_H + 1, BUZZER_ID))
    lid = lid.union(ring)
    for dx, dy in ((0, 0), (3.2, 0), (-3.2, 0), (0, 3.2), (0, -3.2)):
        lid = lid.cut(cyl(bx + dx, by + dy, RIM_Z - 1, WALL + 2, 1.8))

    # Vent slots above the Pi
    for i in range(7):
        x = 18.0 + i * 8.0
        lid = lid.cut(cq.Workplane("XY", origin=(x, 27.0, RIM_Z - 1))
                      .slot2D(34.0, 2.6, 90).extrude(WALL + 2))

    # "CAR FORWARD" arrow pointing at the back wall (the camera faces the driver)
    arrow = (cq.Workplane("XY", origin=(0, 0, RIM_Z + WALL - 0.6))
             .polyline([(78.0, 6.0), (74.0, 12.0), (76.8, 12.0), (76.8, 20.0),
                        (79.2, 20.0), (79.2, 12.0), (82.0, 12.0)]).close().extrude(1.0))
    lid = lid.cut(arrow)
    return lid


def make_reference_boards():
    """Simple stand-ins so the assembly shows where the parts go (not for printing)."""
    pi = box(PI_X0, PI_Y0, PCB_Z, PI_X0 + PI_L, PI_Y0 + PI_W, PCB_TOP)
    hat = box(PI_X0, PI_Y0, PCB_TOP + 16.0, PI_X0 + 65.0, PI_Y0 + PI_W, PCB_TOP + 17.6)
    usb = box(PI_X0 + 66.0, PI_Y0 + 2.0, PCB_TOP, PI_X0 + PI_L + 2.0, PI_Y0 + 54.0, PCB_TOP + 16.0)
    cam_y = W - CAM_STANDOFF
    cam = box(CAM_X - CAM_W / 2, cam_y - 1.0, CAM_TOP_Z - CAM_H, CAM_X + CAM_W / 2, cam_y,
              CAM_TOP_Z)
    lens = (cq.Workplane("XZ", origin=(0, cam_y, 0)).center(CAM_X, CAM_LENS_Z)
            .rect(8.5, 8.5).extrude(-(CAM_STANDOFF - 0.2)))
    imu = box(IMU_X - 10.6, IMU_Y - 14.0, FLOOR_Z + IMU_BOSS_H, IMU_X + 10.6, IMU_Y + 2.4,
              FLOOR_Z + IMU_BOSS_H + 1.6)
    return {"ref_raspberry_pi_5": pi, "ref_ai_hat_plus": hat, "ref_usb_ethernet": usb,
            "ref_camera_module_3_wide": cam.union(lens), "ref_gy521_imu": imu}


if __name__ == "__main__":
    base, lid = make_base(), make_lid()
    out = lambda name: os.path.join(HERE, name)
    cq.exporters.export(base, out("crash_catcher_base.step"))
    cq.exporters.export(lid, out("crash_catcher_lid.step"))
    cq.exporters.export(base, out("crash_catcher_base.stl"), tolerance=0.05, angularTolerance=0.1)
    # Print the lid upside down: top face on the bed, lip pointing up.
    lid_print = lid.rotate((0, 0, 0), (1, 0, 0), 180).translate((0, 0, RIM_Z + WALL))
    cq.exporters.export(lid_print, out("crash_catcher_lid.stl"), tolerance=0.05,
                        angularTolerance=0.1)

    assy = cq.Assembly(name="crash_catcher_enclosure")
    assy.add(base, name="base", color=cq.Color(0.20, 0.22, 0.25))
    assy.add(lid, name="lid", color=cq.Color(0.85, 0.35, 0.15))
    colors = {"ref_raspberry_pi_5": (0.1, 0.5, 0.2), "ref_ai_hat_plus": (0.1, 0.3, 0.6),
              "ref_usb_ethernet": (0.75, 0.75, 0.75), "ref_camera_module_3_wide": (0.1, 0.45, 0.2),
              "ref_gy521_imu": (0.1, 0.2, 0.6)}
    for name, shape in make_reference_boards().items():
        assy.add(shape, name=name, color=cq.Color(*colors[name]))
    assy.export(out("crash_catcher_assembly.step"))
    print("exported to", HERE)
