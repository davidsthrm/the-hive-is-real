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
- **Stitching:** Zwei Spurstücke werden verbunden, wenn höchstens **1 s und 20 px** (eine halbe Biene) dazwischen liegen. **Nie über das Flugloch**, denn dort geht eine Biene rein und eine andere kommt raus.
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
  - Fit auf 2123 ohne Testanteil (Maximum Likelihood, zensiert): kurz **~1,6 s (24 %)**, lang **~72 s (76 %)**, **τ = 4,37 s [2,73–6,94]**, gerundet **4,5 s**. Zwei Prozesse sind klar besser als einer (Likelihood-Ratio-Test, p = 0,005).
  - Erwartet falsch zugeordnet: 1,6 % + 4,5 % der Aufenthalte.
- **Anteil verweilt = S(τ):** der Anteil der Ankünfte, die länger als 4,5 s bleiben.
- **Unsicherheit:** Cluster-Bootstrap über 30-s-Sequenzen, denn Aufenthalte derselben Sequenz hängen zusammen.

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
