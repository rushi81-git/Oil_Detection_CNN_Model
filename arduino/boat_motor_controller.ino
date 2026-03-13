// ============================================================
//  boat_motor_controller.ino  –  Arduino Motor Controller
// ============================================================
//
//  Receives commands from Python via Serial:
//    "SPD:L080:R080\n"  →  set left=80%, right=80%
//    "SPD:L040:R120\n"  →  turn right
//    "SPD:L000:R000\n"  →  full stop
//    "COLLECT\n"        →  trigger collector servo
//    "STATUS\n"         →  reply with sensor data
//
//  Wiring:
//    Motor Driver (L298N or BTS7960):
//      LEFT  motor  → ENA=pin9,  IN1=pin4, IN2=pin5
//      RIGHT motor  → ENB=pin10, IN3=pin6, IN4=pin7
//
//    Collector servo → pin 11
//    Battery voltage divider → A0
//    Ultrasonic sensor (optional) → Trig=12, Echo=13
// ============================================================

#include <Servo.h>

// ── Pin Definitions ──────────────────────────────────────────
// Left motor (L298N channel A)
#define ENA   9
#define IN1   4
#define IN2   5

// Right motor (L298N channel B)
#define ENB  10
#define IN3   6
#define IN4   7

// Collector mechanism (servo or pump relay)
#define COLLECTOR_PIN  11

// Sensors
#define VOLTAGE_PIN    A0
#define TRIG_PIN       12
#define ECHO_PIN       13

// ── Safety limits ─────────────────────────────────────────────
#define MAX_SPEED        230   // PWM max (0-255). Limit for safety
#define MIN_SPEED         40   // Below this motors don't move
#define WATCHDOG_TIMEOUT 2000  // ms: stop if no command received

// ── State ─────────────────────────────────────────────────────
Servo collectorServo;
int   leftSpeed   = 0;
int   rightSpeed  = 0;
unsigned long lastCmdTime = 0;
bool  collecting  = false;
unsigned long collectStart = 0;

String inputBuffer = "";


// ═══════════════════════════════════════════════════════════════
void setup() {
  Serial.begin(9600);

  // Motor pins
  pinMode(ENA, OUTPUT); pinMode(IN1, OUTPUT); pinMode(IN2, OUTPUT);
  pinMode(ENB, OUTPUT); pinMode(IN3, OUTPUT); pinMode(IN4, OUTPUT);

  // Ultrasonic
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  // Collector
  collectorServo.attach(COLLECTOR_PIN);
  collectorServo.write(0);   // retracted position

  setMotors(0, 0);
  Serial.println("BOAT_READY");
}


// ═══════════════════════════════════════════════════════════════
void loop() {
  unsigned long now = millis();

  // ── Read serial commands ────────────────────────────────────
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') {
      processCommand(inputBuffer);
      inputBuffer = "";
    } else {
      inputBuffer += c;
    }
  }

  // ── Watchdog: stop if Python hasn't sent a command recently ─
  if (now - lastCmdTime > WATCHDOG_TIMEOUT && lastCmdTime > 0) {
    setMotors(0, 0);
    Serial.println("WATCHDOG_STOP");
  }

  // ── Collector: retract after 2 seconds ──────────────────────
  if (collecting && now - collectStart > 2000) {
    collectorServo.write(0);
    collecting = false;
    Serial.println("COLLECT_DONE");
  }

  // ── Send status every 500ms ─────────────────────────────────
  static unsigned long lastStatus = 0;
  if (now - lastStatus > 500) {
    sendStatus();
    lastStatus = now;
  }
}


// ═══════════════════════════════════════════════════════════════
//  Command parser
// ═══════════════════════════════════════════════════════════════
void processCommand(String cmd) {
  cmd.trim();
  lastCmdTime = millis();

  if (cmd.startsWith("SPD:")) {
    // Format: SPD:L080:R080
    // Extract left speed
    int lIdx = cmd.indexOf('L');
    int rIdx = cmd.indexOf('R');
    if (lIdx >= 0 && rIdx >= 0) {
      int L = cmd.substring(lIdx + 1, lIdx + 4).toInt();
      int R = cmd.substring(rIdx + 1, rIdx + 4).toInt();
      L = constrain(L, 0, 100);
      R = constrain(R, 0, 100);
      setMotors(L, R);
      Serial.print("ACK:L");
      Serial.print(L);
      Serial.print(":R");
      Serial.println(R);
    }

  } else if (cmd == "COLLECT") {
    triggerCollector();
    Serial.println("COLLECTING");

  } else if (cmd == "STOP") {
    setMotors(0, 0);
    Serial.println("STOPPED");

  } else if (cmd == "STATUS") {
    sendStatus();

  } else {
    Serial.print("UNKNOWN:");
    Serial.println(cmd);
  }
}


// ═══════════════════════════════════════════════════════════════
//  Motor control
//  speed: 0–100 (percent)
// ═══════════════════════════════════════════════════════════════
void setMotors(int leftPct, int rightPct) {
  leftSpeed  = leftPct;
  rightSpeed = rightPct;

  // Left motor
  int leftPWM = percentToPWM(leftPct);
  if (leftPWM == 0) {
    digitalWrite(IN1, LOW); digitalWrite(IN2, LOW);
    analogWrite(ENA, 0);
  } else {
    digitalWrite(IN1, HIGH); digitalWrite(IN2, LOW);
    analogWrite(ENA, leftPWM);
  }

  // Right motor
  int rightPWM = percentToPWM(rightPct);
  if (rightPWM == 0) {
    digitalWrite(IN3, LOW); digitalWrite(IN4, LOW);
    analogWrite(ENB, 0);
  } else {
    digitalWrite(IN3, HIGH); digitalWrite(IN4, LOW);
    analogWrite(ENB, rightPWM);
  }
}

int percentToPWM(int pct) {
  if (pct <= 0) return 0;
  // Map 0-100% → MIN_SPEED-MAX_SPEED PWM
  return map(constrain(pct, 0, 100), 0, 100, MIN_SPEED, MAX_SPEED);
}


// ═══════════════════════════════════════════════════════════════
//  Collector mechanism
// ═══════════════════════════════════════════════════════════════
void triggerCollector() {
  collecting    = true;
  collectStart  = millis();
  collectorServo.write(90);   // extend to collect
}


// ═══════════════════════════════════════════════════════════════
//  Status report → Python
// ═══════════════════════════════════════════════════════════════
void sendStatus() {
  // Battery voltage
  float voltage = analogRead(VOLTAGE_PIN) * (5.0 / 1023.0) * 3.0;

  // Ultrasonic distance (cm)
  long dist = readUltrasonic();

  Serial.print("STATUS:");
  Serial.print("L="); Serial.print(leftSpeed);
  Serial.print(",R="); Serial.print(rightSpeed);
  Serial.print(",V="); Serial.print(voltage, 2);
  Serial.print(",D="); Serial.print(dist);
  Serial.println();
}

long readUltrasonic() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);
  long duration = pulseIn(ECHO_PIN, HIGH, 30000);
  return duration * 0.034 / 2;   // cm
}
