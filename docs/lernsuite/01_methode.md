# 01 – Die Methode Schritt für Schritt

Stand 30.11.2026 abends, alle Zahlen nach der aktuellen Flugloch-Regel ([00](00_flugloch.md)). Die Frage: **Wie lange bleibt jede Biene auf dem Flugbrett, und welcher Anteil der ankommenden Bienen verweilt?** Gemessen wird die Zeit, nicht das Verhalten.

## 1. Daten

- Datensatz „thehiveisreal“ (Schutera 2026, CC BY-NC 4.0): zwei Aufnahmen vom Flugloch, **2123** (Training, Val, Test) und **2125** (ein anderer Aufbau, nur Test). 59,94 Bilder/s, Hochformat.
- **ROI = das Flugbrett** als Polygon je Aufnahme. Eine Biene ist auf dem Brett, wenn der Mittelpunkt ihrer Maske im Polygon liegt.
- **Split nach Zeit, mit 30 s Puffer** zwischen den Blöcken: Nachbarbilder sind fast gleich, ein zufälliger Split würde Test ins Training schmuggeln.

## 2. Finden (Station 4)

- **92 Bilder mit 5.851 Bienen als Masken gelabelt** (40 Training, 12 Val, 40 Test), mit SAM 2.1 als Klickhilfe. Val und Test komplett von Hand, Vorlabels eines ersten Modells nur im Training.
- **Detektor YOLO26s-seg:** Er gibt jede Biene als Maske mit Box und Konfidenz aus. AP50 **0,98** (Test 2123) und **0,97** (Test 2125).
- **Baseline ohne Lernen** (Hintergrund abziehen, Farbe, Fleck trennen): 0,69 → **0,30** auf 2125. Das gelernte Modell überträgt sich, die Baseline nicht.

## 3. Verfolgen (Station 5)

- **ByteTrack:** Für jede Spur sagt ein Kalman-Filter die Position im nächsten Bild voraus. Die Detektion mit der am besten passenden Box bekommt dieselbe Nummer. Erst kommen die sicheren Detektionen (≥ 0,6), dann in einer zweiten Runde die halb verdeckten. Eine neue Spur startet erst ab 0,7, eine verlorene Biene wartet 1 s.
- **Stitching:** Zwei Spurstücke werden verbunden, wenn höchstens **1 s und 20 px** (eine halbe Biene; in 2125 30 px) dazwischen liegen. **Nie über das Flugloch**, denn dort geht eine Biene rein und eine andere kommt raus.
- **Wahrheit von Hand:** 873 Bienen mit einem eigenen Klick-Werkzeug durchs Video verfolgt (ohne Modellhilfe). Darauf wird alles eingestellt und gemessen.

## 4. Vom Spurstück zum Aufenthalt: Anfang und Ende

Jeder Aufenthalt hat einen Anfang und ein Ende. Beide sind entweder **gesehen** oder **zensiert** (nicht gesehen, also „mindestens so lange“). Geprüft wird in dieser Reihenfolge:

| Situation | Ende | Anfang |
|---|---|---|
| Ein anderes Spurstück beginnt / endet innerhalb von 1 s und 1 Bienenlänge | **Abriss → zensiert** | **Abriss → keine Ankunft** |
| Innerhalb von 1,5 Bienenlängen unter der Oberkante (Flugloch) | in den Stock → gesehen | aus dem Stock → Ankunft |
| Innerhalb von 1 Bienenlänge vor der Vorderkante | über die Kante weg → gesehen | über die Kante gekommen → Ankunft |
| Spur kreuzt die Brettlinie | verlassen → gesehen | betreten → Ankunft |
| ≥ 2 Nachbarinnen in 1 Bienenlänge | Traube → zensiert | aus der Traube → keine Ankunft |
| Bildrand, Clipanfang/-ende | zensiert | zensiert |
| sonst | verloren → zensiert | aufgetaucht → Ankunft |

- **Zwei Bänder:** oben das Flugloch-Band (1,5 Bienenlängen, rein/raus aus dem Stock), unten das Vorderkanten-Band (1 Bienenlänge, weg vom Brett oder aufs Brett gekommen). Nur dort und an der Brettlinie gilt ein Ende als gesehen. Auf Val gingen von 80 gesehenen Abgängen von Hand 57 in den Stock, 15 liefen über die Vorderkante, 8 flogen ab.
- **Abriss heißt nicht „gleiche Biene“:** Das neue Stück daneben ist vermutlich dieselbe Biene, sicher ist das in einer Traube nicht. Deshalb wird nichts zusammengeklebt: Der Aufenthalt zählt bis zum Abriss als „mindestens so lange“, das neue Stück zählt nicht als Ankunft.
- **Ankunft** = Aufenthalt mit gesehenem Anfang, länger als 0,25 s (kürzer ist von Flackern nicht zu unterscheiden; von Hand ist kein Aufenthalt kürzer als 0,68 s).
- In 2125 gilt alles in **Bienenlängen** (40 px in 2123, 60 px in 2125).
- 2123, ganze Aufnahme: 3.591 Ankünfte. Enden: Abriss 65 %, über die Kante 18 %, in den Stock 9 %, Traube 3 %, verloren 3 %, Rest Rand/Clipende. **Zensiert 73 %** (2125: 83 %).

## 5. Trennen: Kaplan–Meier und τ (Station 6)

- **Kaplan–Meier (1958):** Sekunde für Sekunde wird gefragt, wer von den noch Anwesenden jetzt geht. Eine zensierte Biene zählt mit, solange man sie sieht, und fällt dann heraus, ohne als „gegangen“ zu zählen. Ergebnis ist die Kurve S(t) = Anteil der Ankünfte, die nach t Sekunden noch da sind.
- **τ aus den eigenen Daten (Sibly et al. 1990):** Die Dauern sind eine Mischung aus zwei Exponentialverteilungen, einem schnellen Prozess (Durchgang) und einem langsamen (Verweilen). τ ist die Grenze, an der möglichst wenige Aufenthalte der falschen Sorte zugeordnet werden.
  - Fit auf 2123 ohne Testanteil (Maximum Likelihood, zensiert): kurz **~1,6 s (24 %)**, lang **~72 s (76 %)**, **τ = 4,37 s [2,73–6,94]**, gerundet **4,5 s**. Zwei Prozesse sind klar besser als einer (Likelihood-Ratio-Test, p ≤ 0,005).
  - Erwartet falsch zugeordnet: 1,6 % + 4,5 % der Aufenthalte.
- **Anteil verweilt = S(τ):** der Anteil der Ankünfte, die länger als 4,5 s bleiben.
- **Unsicherheit:** Cluster-Bootstrap über 30-s-Sequenzen, denn Aufenthalte derselben Sequenz hängen zusammen.

### 5a. Kaplan–Meier an fünf Bienen

**In zwei Sätzen:** Kaplan–Meier fragt bei jedem gesehenen Weggehen: Von denen, die ich gerade noch sehe, wie viele bleiben? Die Antworten werden malgenommen, und eine verlorene (zensierte) Biene zählt mit, solange ich sie sehe, danach einfach nicht mehr.

**Bild 1: die Bienen** (0 = die Ankunft jeder einzelnen Biene, egal zu welcher Uhrzeit)

```
     0    1    2    3      4,5 s
A    ─────X
B    ──────────?
C    ───────────────X
D    ──────────────────────┼──▶
E    ──────────────────────┼──▶
          ^         ^
   4/5 bleiben   2/3 bleiben
```

X: gesehen, wie sie geht. ?: verloren (zensiert). Pfeil: nach 4,5 s noch da.

| Zeit | Was passiert | Rechnung |
|---|---|---|
| 1 s | 5 Bienen im Blick, A geht | 4 von 5 bleiben |
| 2 s | B verschwindet | keine Rechnung, B zählt ab jetzt nicht mehr mit |
| 3 s | 3 im Blick (C, D, E), C geht | 2 von 3 bleiben |
| 4,5 s | Ergebnis | 4/5 × 2/3 = **53 %** verweilen |

**Warum malnehmen?** Wer nach 4,5 s noch da ist, muss beide Momente überstehen: 80 % überstehen Sekunde 1, davon zwei Drittel Sekunde 3.

**Bild 2: dasselbe als Kurve.** Eine Stufe gibt es nur bei einem X. Bei B steht nur ein Strich (┿), die Kurve fällt dort nicht.

```
Anteil noch da
100 % ┤━━━━┓
 80 % ┤    ┗━━━━┿━━━━┓
 53 % ┤              ┗━━━━━━●
  0 % └────┬────┬────┬──────┬──
      0    1    2    3      4,5 s
```

**Was passiert mit B?** D und E bleiben sicher länger, das sind 2 Bienen. Bei B weiß ich es nicht. Als B verschwand, sah ich noch C, D und E, und 2 von 3 davon blieben. Also zählt B als 2/3 einer Verweilerin: (2 + 2/3) von 5 = 53 %.

| Umgang mit B | Ergebnis |
|---|---|
| B gilt als gegangen | 2 von 5 = 40 % |
| B wird gestrichen | 2 von 4 = 50 % |
| **Kaplan–Meier** | **53 %** |

Die Wahrheit wäre 40 % (B ging vor 4,5 s) oder 60 % (B blieb).

**Der Haken:** Kaplan–Meier nimmt an, dass B sich verhält wie C, D und E. Aus den Systemdaten allein lässt sich das nicht prüfen, und lange Aufenthalte reißen öfter ab. Deshalb messe ich den Fehler gegen Handklicks auf den Clips (Station 7: −9 / −14 / +3 Punkte).

### 5b. Warum τ = 4,5 s eine Grenze aus Wahrscheinlichkeiten ist

**Das Problem:** Aus der Dauer allein weiß ich nie sicher, ob eine Biene durchgeht oder verweilt. Beide Sorten gehen mit einer festen Wahrscheinlichkeit pro Sekunde:
- **Durchgänger:** im Mittel nach 1,6 s, ein Viertel der Ankünfte
- **Verweiler:** im Mittel nach 72 s, drei Viertel der Ankünfte

Auch eine Verweilerin kann zufällig schon nach 3 s gehen, und ein Durchgänger kann einmal 5 s brauchen. Die beiden Gruppen überlappen. Deshalb gibt es keine Dauer, die sicher trennt, nur eine, die am wenigsten falsch zuordnet.

**Wie wahrscheinlich ist eine Biene mit dieser Dauer eine Verweilerin?** (aus dem Fit auf 2123)

| Dauer | 1 s | 2 s | 3 s | **4,4 s** | 6 s | 8 s | 10 s |
|---|---|---|---|---|---|---|---|
| Wahrscheinlichkeit „Verweilerin“ | 12 % | 20 % | 31 % | **50 %** | 73 % | 90 % | 97 % |

**Woher weiß ich, was „Verweilerin“ heißt, bevor es τ gibt?** Die Reihenfolge ist umgekehrt: Erst kommen die zwei Sorten, daraus folgt τ.
1. **Die Sorten definiert das Modell, nicht eine Schwelle.** „Verweilerin“ heißt: Ihr Aufenthalt stammt aus dem langsamen Prozess (im Mittel 72 s), „Durchgänger“: aus dem schnellen (1,6 s). Kein einzelner Aufenthalt trägt ein Etikett.
2. **Die Sorten liest der Fit aus der Form aller Dauern zusammen ab.** Auf einer Log-Skala knickt die Überlebenskurve: Erst fällt sie steil, das sind die schnellen Abgänge, dann flach, das sind die langsamen. Aus Steilheit, Flachheit und Knick folgen die beiden Mittelwerte und die Mischung 24 : 76 (§6 der Vertiefung). Bild dazu: Glühbirnen zweier Sorten in einer Kiste ohne Aufdruck. Auch ohne Aufdruck zeigen die Brenndauern aller Birnen zusammen, dass es eine kurzlebige und eine langlebige Sorte gibt, und wie lange jede im Mittel hält.
3. **Erst dann folgt die Tabelle, per Bayes.** Eine Biene ist nach genau 2 s gegangen. Wie wahrscheinlich ist das bei jeder Sorte?
   - Durchgänger: 24 % Anteil × Wahrscheinlichkeit, genau nach 2 s zu gehen (hoch, ihr Mittel ist 1,6 s)
   - Verweiler: 76 % Anteil × Wahrscheinlichkeit, genau nach 2 s zu gehen (klein, ihr Mittel ist 72 s)
   - Der Verweiler-Teil an der Summe ist **20 %**. Bei 8 s ist ein Durchgänger kaum noch denkbar, also **90 %**.

   Gerechnet: 2 s → 0,0103 ÷ (0,0423 + 0,0103) = 20 %; 8 s → 0,0095 ÷ (0,0011 + 0,0095) = 90 %.
4. **τ ist nur die Stelle, an der die Tabelle 50 % erreicht.** Es wird nicht vorher festgelegt, sondern zuletzt abgelesen. Nichts ist im Kreis gerechnet.

**In einem Satz:** „Verweilen heißt bei mir nicht ‚länger als 4,5 s‘. Es heißt: aus dem langsamen der zwei Prozesse, die die Dauern aller Ankünfte zusammen zeigen. Die 4,5 s sind erst das Ergebnis: ab da ist die langsame Sorte wahrscheinlicher.“

Die Tabelle gilt für eine Biene, deren Ende man gesehen hat. Bei einem Abriss weiß man nur „mindestens so lange“. Dann ist die langsame Sorte noch wahrscheinlicher, nach 3 s schon 95 % (Vertiefung §6).

**τ ist genau die Stelle, an der es 50 : 50 steht** (4,37 s, gerundet 4,5 s). Darunter ist „Durchgänger“ die bessere Wette, darüber „Verweilerin“. An dieser Stelle ordnet man die wenigsten Aufenthalte falsch zu (Slater & Lester 1982, Sibly et al. 1990):
- Ein Durchgänger bleibt nur mit 6 % Wahrscheinlichkeit länger als 4,5 s. Das sind 1,6 % aller Aufenthalte.
- Eine Verweilerin geht nur mit 6 % Wahrscheinlichkeit früher. Das sind 4,5 % aller Aufenthalte.

Schiebt man τ nach links oder rechts, wird eine der beiden Fehlergruppen größer, als die andere kleiner wird.

**In einem Satz:** „Aus der Dauer allein weiß ich nie sicher, wer durchgeht und wer verweilt. Bei 4,5 Sekunden steht es 50 : 50, dort ordne ich die wenigsten falsch zu: Nur etwa 6 % jeder Sorte landen auf der falschen Seite.“

## 6. Messen, wie gut es ist (Station 7)

- **Drei Ebenen:** Finden (AP50 auf Testbildern), Verfolgen (Aufenthalte gegen Handwahrheit), Anteil (Systemausgabe gegen Handwahrheit).
- **F1 verweilen:** Positiv ist „verweilt“. F1 beantwortet zwei Fragen auf einmal: Stimmt das System, wenn es „verweilt“ sagt? Und findet es alle, die verweilen? Zum Vergleich der graue Strich: jede Biene „verweilt“ nennen, F1 = 2p/(1+p).
- **Anteil:** von Hand (hohl) gegen Modell (voll), Fehler in Prozentpunkten, Bootstrap über Aufenthalte.
- **Clips:** Val 2123 (30 s, 167 Bienen), Test 2123 (60 s, 288), Test 2125 (60 s, 159).
- **Ganz verfolgt** (eine Spur deckt ≥ 80 % des Aufenthalts, also ohne Nummernwechsel über fast die ganze Zeit): 40 / 33 / 37 % der Bienen; ein Aufenthalt zerfällt im Median in 4 / 5 / 4 Spurstücke.

## 7. Der Dienst (Station 8)

Aus einem Video werden Anteil, Verteilung und 5-min-Fenster. Der Renderer zeigt das sichtbar: Maske, Sekunden auf dem Brett, **≥** bei unbekanntem Anfang, grün unter τ und violett darüber, dazu eine Zählerkarte (erkannt / passiert / verweilt).

## Woher die Zahlen kommen

`reports/survival/…_fr1_40_fp40/summary.md` (τ), `reports/share/…__tau4.5_final_C3/summary.md` (Anteile, Fenster), `reports/test/c3_after_test/` (Testclips), `reports/tracking/human_ceiling/human_reference_C3.md` (Mensch gegen Modell), `reports/tracking/censoring_audit/summary.md` (Zerlegung der Enden).
