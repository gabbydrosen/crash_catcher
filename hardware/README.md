# Crash Catcher hardware

## Schematic (KiCad)

| File | What it is |
|---|---|
| `schematic/crash_catcher.kicad_sch` | The schematic. Open it in KiCad 7, 8 or 9 (free, kicad.org) |
| `schematic/crash_catcher.kicad_pro` | KiCad project file (open this one in KiCad) |
| `schematic/crash_catcher_schematic.pdf` | Plotted by KiCad, A4 |
| `schematic/crash_catcher_schematic.svg` | Plotted by KiCad, scalable for a poster |
| `schematic/crash_catcher_schematic.png` | 200 dpi image of the PDF |

Every symbol comes from KiCad's official libraries. The Raspberry Pi 5 uses
KiCad's `Raspberry_Pi_2_3` symbol, because the 40-pin header pinout is the
same on the Pi 2, 3, 4 and 5. GPIO numbers match `crash_catcher/config.py`.

## Enclosure (CAD)

| File | What it is |
|---|---|
| `enclosure/crash_catcher_assembly.step` | Box, lid and stand-in boards showing where each part sits. **Import this into Onshape.** |
| `enclosure/crash_catcher_base.step` | The box on its own |
| `enclosure/crash_catcher_lid.step` | The lid on its own |
| `enclosure/crash_catcher_base.stl` | Box, ready to slice and 3D print |
| `enclosure/crash_catcher_lid.stl` | Lid, already flipped upside down for printing |
| `enclosure/enclosure.py` | Parametric CadQuery source. Change a number at the top and rerun to regenerate every file |

**Importing into Onshape:** open or create a document, click the **+** at the
bottom left, choose **Import**, and pick the STEP file. Onshape turns it into
a Part Studio you can measure, section, edit and make drawings from
(**+** > **Create Drawing**).

**Outside size:** 91.3 × 82.8 × 50.8 mm (box 48.4 mm tall, plus a 2.4 mm lid).

**What's in it:**
- Raspberry Pi 5 on four 5 mm standoffs (M2.5 screws). There's room for the Active Cooler and the AI HAT+ on its 16 mm spacers, with jumper wires on top.
- Back wall: USB-C power and two micro HDMI openings.
- Right wall: open for the USB and Ethernet ports.
- Left wall: microSD access and vent slots.
- Front wall: Camera Module 3 Wide on four M2 posts, behind a flared lens opening so the wide lens isn't blocked. The camera faces the driver.
- Floor: two M3 bosses that hold the GY-521 (MPU-6050) flat and rigid. Also a hex pocket for a 1/4"-20 nut, so the box screws onto a camera tripod or phone mount.
- Lid: two hooks at the back and two M3 countersunk screws at the front, a press-fit hole for the 5 mm LED, a holding ring and sound holes for the 12 mm buzzer, vent slots, and an arrow showing the car's forward direction.

**Check before printing.** These dimensions come from manufacturer drawings
but weren't measured from your parts. Check them with calipers and adjust the
numbers marked `[verify]` in `enclosure.py`:
- Camera Module 3 Wide: lens position and hole spacing
- GY-521: hole spacing (boards from different sellers vary)
- Pi 5 port positions

**Print settings (PLA or PETG):** 0.2 mm layers, 3 walls, 20% infill. Print the
base upright and the lid upside down, as in the STL. No supports needed
except a little for the port openings, depending on your printer. Use PETG
if the box will sit in a hot car.

**Hardware:** 4 × M2.5 × 6 screws (Pi), 4 × M2 × 5 self-tapping screws (camera),
2 × M3 × 6 self-tapping screws (IMU), 2 × M3 × 10 countersunk screws (lid),
1 × 1/4"-20 hex nut (tripod mount; drop it into the pocket before mounting the Pi).

## Wiring

| Part | Part pin | Pi GPIO (BCM) | Pi physical pin |
|---|---|---|---|
| GY-521 | VCC | 3.3V | 1 |
| | GND | GND | 9 |
| | SDA | GPIO2 | 3 |
| | SCL | GPIO3 | 5 |
| RGB LED (via 220 Ω) | Red | GPIO17 | 11 |
| | Green | GPIO27 | 13 |
| | Blue | GPIO22 | 15 |
| | Common cathode | GND | 14 |
| Buzzer (via 100 Ω) | + | GPIO18 | 12 |
| | − | GND | 20 |
