// arduino_latensi.ino — LED uji latensi untuk 12_uji_latensi.py
// Kirim '1' lewat serial -> LED nyala, '0' -> LED mati.
// LED (dengan resistor ~1 kOhm) di pin 8 ke GND. Arahkan ke kedua kamera.
// Bisa juga STM32 / ESP32: logikanya sama.
#ifdef ESP32
const int LED_PIN = 2;   // ESP32: LED bawaan di GPIO 2 (kebanyakan board)
#else
const int LED_PIN = 8;   // Arduino: LED + resistor 1 kOhm di pin 8
#endif

void setup() {
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  Serial.begin(115200);
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c == '1') digitalWrite(LED_PIN, HIGH);
    else if (c == '0') digitalWrite(LED_PIN, LOW);
  }
}
