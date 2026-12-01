# 02 – Alle Zahlen auf einen Blick

Stand 30.11.2026 abends. Jede Zahl mit 95-%-Intervall und n, wo es eines gibt. Quelle in der letzten Spalte.

## Folie 2 – Methode

| was | Zahl | Quelle |
|---|---|---|
| gelabelte Bilder / Bienen | 92 / 5.851 (40 Training, 12 Val, 40 Test) | Labels v1.2 |
| von Hand verfolgte Bienen | 873, rund 8,8 h Klicken, mit Masken ~30 h Labeln | facts.md |
| Stitching | ≤ 1 s und ≤ 20 px, nie über das Flugloch | Tracking P1 |
| Nummern in 30 s (Val, vor dem Stitching) | Standard-ByteTrack 1.435, eingestellt 714; von Hand 167 Bienen | Spurdateien V1 |
| ganz verfolgt ohne / mit Stitching (Val) | 35 % → 40 % (553 → 470 Stücke); Anteil und F1 fast gleich | Nachrechnung 30.11. |
| Abriss-Regel | anderes Stück startet/endet in ≤ 1 s und ≤ 1 Bienenlänge → zensiert | 00 §3 |
| Flugloch-Band (rein/raus) | 1,5 Bienenlängen unter der Oberkante (60 px in 2123, 90 px in 2125) | 00 §3 |
| Vorderkanten-Band (weg/gekommen) | 1 Bienenlänge vor der Vorderkante (40 px in 2123, 60 px in 2125) | 00 §3 |
| gesehene Abgänge von Hand (Val) | 80: 57 in den Stock, 15 über die Vorderkante gelaufen, 8 abgeflogen | Handwahrheit V1 |
| Handklicks „in den Stock“ | Median 1,07 Bienenlängen unter der Kante, 100 % innerhalb 1,5 (n = 79) | censoring_audit |
| τ | **4,5 s** (Fit 4,37 [2,73–6,94]), 2123 ohne Test; bei 4,4 s 50 : 50 Durchgänger/Verweilerin, je ~6 % falsch zugeordnet | survival |
| τ-Empfindlichkeit | Mindestdauer 0 s: 0,9 s (Flackern als schneller Prozess; 1.336 Schnipsel ≤ 0,25 s, 324 nur ein Bild); 0,5 s: 6,8 s; drei Prozesse: 15 s (bzw. 5,4 s bei 0 s) | survival |
| zwei Prozesse | kurz ~1,6 s (24 %), lang ~72 s (76 %); 1 vs. 2 Prozesse p ≤ 0,005 | survival |
| Baseline „Spurende = Ende“ (Val) | **18 % statt 92 %** verweilen | naive_baseline |
| Trackerfinale neu (Val, 30.11.) | Anteilsfehler P1 −0,09, keiner besser (meist gleichauf, OC-SORT −0,22); F1 CoTracker3-Bewegung 0,72 vs. 0,69 | final_race_C3 |

## Folie 3 – Ergebnisse

**Station 7, wie gut**

| Clip (Bienen von Hand) | F1 verweilen [95 %] | Raten: jedes Spurstück „verweilt“ | Anteil von Hand → Modell | Fehler [95 %] |
|---|---|---|---|---|
| Val 2123 (167) | **0,69** [0,62–0,74] | 0,48 | 92 % → 83 % | **−9** [−22, +4] |
| Test 2123 (288) | **0,66** [0,62–0,70] | 0,45 | 92 % → 78 % | **−14** [−24, −3] |
| Test 2125 neu (159) | **0,76** [0,71–0,82] | 0,40 | 75 % → 78 % | **+3** [−14, +18] |

- **Grauer Strich beim Anteil** (dieselben Spurstücke, Spurende = Ende): **37 / 38 / 29 %** statt 92 / 92 / 75 % von Hand, Fehler −55 / −54 / −46 Punkte (`reports/test/c3_after_test/*__C3_trackend_is_end_tau4.5.json`).
- **Konstantes „verweilt“ auf den Handbienen** (entscheidbare Handbienen verweilen zu 97 / 97 / 90 %): F1 **0,99 / 0,99 / 0,94**, also besser als das System pro Biene (08 §7).
- Finden: AP50 **0,98 / 0,97**; Baseline ohne Lernen **0,69 / 0,30**.
- Ganz verfolgt (eine Spur deckt ≥ 80 % des Aufenthalts): **40 / 33 / 37 %** (n = 167 / 288 / 159; Wilson [32–47] / [28–39] / [30–45]). Spurstücke je Aufenthalt, Median: 4 / 5 / 4.
- Ankünfte im Testclip (von Hand / Modell): Val 55 / 64, Test 2123 86 / 119, Test 2125 60 / 53.

**Mensch gegen Modell** (gleiche 10 s, zweimal blind geklickt; ganz verfolgt ≥ 80 %)

| verdeckt | n | Mensch | Modell |
|---|---|---|---|
| selten (< 5 %) | 61 | 92 % | **79 %** |
| manchmal (5–25 %) | 43 | 88 % | **33 %** |
| oft (≥ 25 %) | 23 | 65 % | **26 %** |
| alle | 127 | 86 % | 54 % |

**Kurve (Kaplan–Meier, Achse 0–30 s)**
- 2123: n = **3.591** Ankünfte, **73 %** zensiert; schneidet τ bei **77 %**.
- 2125: n = **538**, **83 %** zensiert; schneidet τ bei **81 %**.
- Nach 30 s noch beobachtet: 6,0 % (217 von 3.591) bzw. 2,4 % (13 von 538). Längster Aufenthalt 288 s (2123).

**Station 8, wie viele**
- **2123: 77 % [75–79 %], n = 3.591.** Je 5 min: **74–83 %**, kein Trend über die Zeit; die zwei sonnigen Fenster liegen etwas höher (81 und 83 % gegen 74–78 %), Licht und Uhrzeit fallen zusammen (Frage 31).
- 2125: 81 % [75–86 %], n = 538 (eine Aufnahme, ein anderer Aufbau).

**Station 9, offen**
- Nur eine neue Aufnahme (2125).
- 87 % der Verwechslungen passieren nach einer Verdeckung (Fehleranalyse auf Tracker-Ebene, unabhängig von der Flugloch-Regel).
- Als Nächstes: Trauben Biene für Biene labeln; Bienen markieren (RFID).

## Demo (Folie 2, Video links)

Aufnahme 2125, 140–160 s, τ = 4,5 s. Grün = unter 4,5 s, violett = verweilt, **≥** = Anfang nicht gesehen. Zählerkarte am Ende: erkannt 30, passiert 3, verweilt 21 (Aufenthalte seit Clipstart; „passiert“ nur, wenn Anfang und Ende gesehen sind; ein Folgestück nach einem Abriss zählt nicht noch einmal).

## Welche Intervalle es gibt und wie oft gezogen wird

Alle sind 95-%-Intervalle aus einem Bootstrap: wiederholt mit Zurücklegen ziehen, die Zahl jedes Mal neu rechnen, die mittleren 95 % der Ergebnisse sind das Intervall. Fester Seed 0. **Sie unterscheiden sich darin, was gezogen wird.**

| Zahl | Intervall | gezogen wird | wie oft | was es abdeckt |
|---|---|---|---|---|
| Anteil 2123, ganze Aufnahme (Kurve oben rechts) | 77 % [75–79], n = 3.591 Ankünfte | ganze 30-s-Sequenzen (Cluster) | 1.000 | nur die Stichprobe: welche Sequenzen man zufällig hat |
| Anteil 2125 | 81 % [75–86], n = 538 | ganze 30-s-Sequenzen | 1.000 | dasselbe, weniger Sequenzen → breiter |
| τ | 4,37 s [2,73–6,94] | ganze 30-s-Sequenzen, Fit jedes Mal neu | 500 | Unsicherheit der Grenze |
| Anteilsfehler auf den Clips (Folie 3 links) | −9 [−22, +4] / −14 [−24, −3] / +3 [−14, +18] | Aufenthalte: Handbiene mit ihrer Spur, dazu die unzugeordneten | 2.000 | wie genau das Verfahren misst, auf 167 / 288 / 159 Handbienen |
| Mensch gegen Modell (unten rechts) | z. B. selten 92 % [85–98] | Bienen der jeweiligen Gruppe | 2.000 | Stichprobe der Bienen, nicht ein dritter Klickdurchgang (Frage 40) |

- **Warum ganze Sequenzen beim Anteil:** Aufenthalte derselben 30 s teilen Licht, Gedränge und teils dieselben Bienen. Einzeln gezogen täte man so, als wären sie unabhängig, und das Intervall wäre zu schmal.
- **Wichtigster Satz:** Die [75–79] sagt nur, wie stark der Anteil mit anderen Sequenzen schwanken würde. Wie weit das Verfahren selbst danebenliegt, misst der Clipfehler (−14 auf Test 2123). Beides zusammen ist die ehrliche Unsicherheit (K1 im Kreuzverhör).
- **Alle Bootstrap-Intervalle aus einem Clip sind eher zu schmal**, weil Bienen eines Clips zusammenhängen.
