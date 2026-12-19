# LAN Monitor — Paket Kayıp & Latency Analizi

Bitirme projesi için gerçek zamanlı ağ izleme dashboard'u.

## Dosyalar

```
index.html   ← Frontend (tarayıcıda açın)
server.py    ← Backend WebSocket sunucusu (Python)
```

---

## Kurulum & Çalıştırma

### 1. Python bağımlılığını yükle

```bash
pip install websockets
```

### 2. IP adreslerini ayarla

`server.py` dosyasını açın ve üstteki `DEVICES` listesini kendi ağınıza göre düzenleyin:

```python
DEVICES = [
    {"id": "pc1", "name": "Bilgisayar 1", "ip": "192.168.1.10"},
    {"id": "pc2", "name": "Bilgisayar 2", "ip": "192.168.1.11"},
    {"id": "pc3", "name": "Bilgisayar 3", "ip": "192.168.1.12"},
]
```

`index.html` içindeki `DEVICES` dizisinde de aynı IP'leri güncelleyin (görsel etiketler için).

### 3. Sunucuyu başlat

```bash
python server.py
```

### 4. Frontend'i aç

`index.html` dosyasını herhangi bir tarayıcıda açın.
WebSocket URL alanına şunu yazıp **Bağlan**'a basın:

```
ws://localhost:8765
```

> Eğer frontend farklı bir bilgisayarda açılacaksa, `localhost` yerine sunucunun IP'sini yazın:
> `ws://192.168.1.5:8765`

---

## WebSocket Veri Formatı

Sunucu her saniye her cihaz için şu JSON'u yayınlar:

```json
{
  "device":    "pc1",
  "name":      "Bilgisayar 1",
  "ip":        "192.168.1.10",
  "latency":   8.4,
  "loss":      0.0,
  "jitter":    1.2,
  "min":       6.1,
  "max":       11.3,
  "alive":     true,
  "timestamp": 1711500000
}
```

| Alan | Açıklama |
|------|----------|
| `device` | Cihaz kimliği (DEVICES listesindeki `id`) |
| `latency` | Ortalama ping süresi (ms) |
| `loss` | Paket kayıp oranı (%) |
| `jitter` | Gecikme dalgalanması (ms) |
| `min` / `max` | Minimum / maksimum RTT (ms) |
| `alive` | Cihaza erişilebiliyor mu? |

---

## Dashboard Özellikleri

- **3 Cihaz Kartı** — Anlık latency, paket kaybı, min/max/ort/jitter, sparkline grafik
- **Uptime/Downtime Geçmişi** — Son 60 ölçümün renkli blok zinciri + yüzde
- **Latency Grafiği** — 60 saniyelik geçmiş, 3 cihaz karşılaştırmalı
- **Jitter Paneli** — Göreli bar grafiği
- **Özet Metrikler** — Ort. gecikme, max kayıp, teslimat oranı, max jitter
- **WebSocket Log** — Tüm mesajlar timestamp ile

---

## Durum Renk Kodları

| Renk | Durum | Koşul |
|------|-------|-------|
| 🟢 Yeşil | Çevrimiçi | Loss < 2% ve latency normal |
| 🟡 Sarı | Uyarı | Loss > 2% veya latency yüksek |
| 🔴 Kırmızı | Erişilemiyor | Loss > 8% veya cihaz yanıt vermiyor |
