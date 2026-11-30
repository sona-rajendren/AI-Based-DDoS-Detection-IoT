#include <WiFi.h>
#include <PubSubClient.h>

// Set these locally. Do not commit real Wi-Fi passwords or credentials.
const char* WIFI_SSID = "ESP32";
const char* WIFI_PASSWORD = "Presidency123";
const char* MQTT_HOST = "10.36.238.49"; // Laptop's current Wi-Fi IPv4 address
const uint16_t MQTT_PORT = 1883;
const char* MQTT_TOPIC = "iot/edge/device01/telemetry";

WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);
unsigned long lastPublishMs = 0;
const unsigned long publishIntervalMs = 2000;
unsigned long messageSequence = 0;

void connectWifi() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.printf("Connecting to Wi-Fi: %s\n", WIFI_SSID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    Serial.print('.');
  }
  Serial.printf("\nWi-Fi connected; ESP32 IP: %s\n", WiFi.localIP().toString().c_str());
}

void connectMqtt() {
  while (!mqttClient.connected()) {
    String clientId = "esp32-device01-" + String((uint32_t)ESP.getEfuseMac(), HEX);
    Serial.print("Connecting to MQTT... ");
    if (mqttClient.connect(clientId.c_str())) {
      Serial.println("connected");
    } else {
      Serial.printf("failed (state %d); retrying in 3 seconds\n", mqttClient.state());
      delay(3000);
      connectWifi();
    }
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);
  connectWifi();
  mqttClient.setServer(MQTT_HOST, MQTT_PORT);
  mqttClient.setBufferSize(256);
}

void loop() {
  connectWifi();
  if (!mqttClient.connected()) connectMqtt();
  mqttClient.loop();

  const unsigned long now = millis();
  if (now - lastPublishMs >= publishIntervalMs) {
    lastPublishMs = now;
    char payload[128];
    snprintf(payload, sizeof(payload),
             "{\"device\":\"esp32_device01\",\"sequence\":%lu,\"status\":\"online\"}",
             ++messageSequence);
    if (mqttClient.publish(MQTT_TOPIC, payload)) {
      Serial.printf("Published: %s\n", payload);
    } else {
      Serial.println("MQTT publish failed");
    }
  }
}
