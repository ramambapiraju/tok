# robot.py - give Tok a body.
# Words -> Tok -> action tokens -> SAFETY CHECK -> servo angles -> arm.
# Works with a 4-servo hobby arm on an Arduino (see arm.ino), or with no
# hardware at all: run with --sim and it prints what the arm would do.
import sys, time

# Where things are on the table, as joint angles in degrees: (base, shoulder, elbow)
SPOTS = {
    "home":  (90, 90, 90),
    "red":   (40, 60, 120),   "blue":  (60, 60, 120),  "green": (80, 60, 120),
    "cup":   (110, 55, 125),  "spoon": (130, 60, 120),
    "bin":   (160, 70, 100),  "tray":  (20, 70, 100),  "box":   (150, 50, 130),
    "me":    (90, 40, 150),
}
GRIP_OPEN, GRIP_CLOSED = 30, 95
LIMITS = [(0, 180), (30, 150), (30, 160), (20, 100)]   # hard joint limits per servo
MAX_STEP_DEG = 3                                        # speed limit: degrees per tick
ALLOWED = {"GO", "GRAB", "DROP", "WAVE", "HOME", "SORRY"}
MAX_ACTIONS = 10

def check_plan(plan: str):
    """The model suggests. This code decides. Anything unexpected is refused."""
    steps = [s.strip() for s in plan.rstrip(".").split(";") if s.strip()]
    if not steps or len(steps) > MAX_ACTIONS:
        return None, "plan empty or too long"
    for s in steps:
        word, *arg = s.split()
        if word not in ALLOWED:
            return None, f"unknown action '{word}'"
        if word == "GO" and (len(arg) != 1 or arg[0] not in SPOTS):
            return None, f"unknown place '{' '.join(arg)}'"
        if word != "GO" and arg:
            return None, f"'{word}' takes no target"
    if steps[0] == "SORRY":
        return [], "declined"
    return steps, "ok"

class SimArm:
    def write(self, angles):
        print("   servos ->", angles)

class SerialArm:
    def __init__(self, port="/dev/ttyUSB0"):
        import serial                                   # pip install pyserial
        self.link = serial.Serial(port, 115200, timeout=1)
        time.sleep(2)                                   # Arduino resets on connect
    def write(self, angles):
        self.link.write((",".join(map(str, angles)) + "\n").encode())

class Arm:
    def __init__(self, driver, verbose=False):
        self.driver, self.verbose = driver, verbose
        self.pose = [*SPOTS["home"], GRIP_OPEN]
    def move_to(self, target):
        target = [min(max(a, lo), hi) for a, (lo, hi) in zip(target, LIMITS)]  # clamp
        while self.pose != target:                      # glide, never jump
            self.pose = [p + max(-MAX_STEP_DEG, min(MAX_STEP_DEG, t - p))
                         for p, t in zip(self.pose, target)]
            if self.verbose or self.pose == target:   # --verbose: every tick, for animation
                self.driver.write(self.pose)
            time.sleep(0.02)
    def run(self, steps):
        for s in steps:
            print(" ", s)
            word, *arg = s.split()
            if word == "GO":    self.move_to([*SPOTS[arg[0]], self.pose[3]])
            if word == "GRAB":  self.move_to(self.pose[:3] + [GRIP_CLOSED])
            if word == "DROP":  self.move_to(self.pose[:3] + [GRIP_OPEN])
            if word == "HOME":  self.move_to([*SPOTS["home"], self.pose[3]])
            if word == "WAVE":
                for b in (60, 120, 60, 120):
                    self.move_to([b, 60, 90, self.pose[3]])

if __name__ == "__main__":
    from tok_robot import load_robot_brain, think
    brain = load_robot_brain()
    arm = Arm(SimArm() if "--sim" in sys.argv else SerialArm(), verbose="--verbose" in sys.argv)
    while True:
        cmd = input("\nyou> ").strip()
        if cmd in ("", "quit"):
            break
        plan = think(brain, cmd)
        print("tok>", plan)
        steps, why = check_plan(plan)
        if steps is None:
            print("safety> refused:", why)
        elif not steps:
            print("safety> Tok declined. Arm stays still.")
        else:
            arm.run(steps)
