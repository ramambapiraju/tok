// arm.ino - Arduino side of Tok's body.
// Receives "base,shoulder,elbow,gripper\n" over USB serial and moves 4 hobby servos.
#include <Servo.h>

Servo joints[4];
const int PINS[4] = {3, 5, 6, 9};
const int LO[4]   = {0, 30, 30, 20};     // same hard limits as robot.py:
const int HI[4]   = {180, 150, 160, 100}; // the hardware double-checks the software

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < 4; i++) joints[i].attach(PINS[i]);
}

void loop() {
  if (Serial.available()) {
    for (int i = 0; i < 4; i++) {
      int angle = Serial.parseInt();
      joints[i].write(constrain(angle, LO[i], HI[i]));
    }
    while (Serial.available() && Serial.read() != '\n') {}
  }
}
