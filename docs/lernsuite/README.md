# Lernsuite „Die Türsteher“ – Wegweiser (Stand 30.11.2026)

Alles, was du für die Präsentation am 01.12.2026 und die offene Fragerunde wissen musst, in einer Reihenfolge, die du durcharbeiten kannst. Deutsch, weil du Deutsch sprichst. Jede Zahl nennt ihre Quelle im Repo; nichts hier ist neu erfunden, neu gemessen ist nur, was in [06_fragen.md](06_fragen.md) mit **„neu 26.11.“** markiert ist (deskriptiv, `scripts/54_project_facts.py`, und die naive Baseline auf V1, `reports/tracking/naive_baseline/`) sowie mit **„neu 29.11.“** zum Ende der Aufenthalte (`scripts/57_end_types.py`) und zum Verfolgen (`scripts/58_tracker_facts.py`); in [10_kreuzverhoer.md](10_kreuzverhoer.md) sind einige Vergleiche (30.11.) aus bereits berichteten Zahlen nachgerechnet.

**Als klickbare Oberfläche im Design „Die Türsteher“:** `docs/lernsuite/app/index.html` im Browser öffnen (neun Stationen, Geschichte Schritt für Schritt, Fragen mit Suche und „sitzt“-Markierung, Karteikarten, dazu der Spickzettel „Zahlen“ und der Übungsblock „Kreuzverhör“). Gebaut aus diesen Markdown-Dateien mit `scripts/06_lernsuite_app.py`; nach jeder Änderung hier neu bauen.

**Nichts fehlt (Stand 30.11.):** Die Stationen erklären auf Deutsch; **Vertiefungen** zum Aufklappen (Station 3 und 4) geben Formeln, Architekturdetails und was im Paper steht; **Station 6, Teil 6** hat Steckbriefe zu 38 Papern. Der **Anhang „Nachschlagen“** der App enthält jede Markdown-Datei des Repos im englischen Original (147 Dokumente: Methode, Ergebnisse, Forschung mit allen Recherche-Notizen, Entscheidungen, Berichte, Archiv), mit aufklappbaren Abschnitten und einer Volltextsuche über alles; Links aus der Lernsuite auf ein Repo-Dokument öffnen es dort.

## Die Dateien
| Datei | Was drin ist | Wann lesen |
|---|---|---|
| [01_geschichte.md](01_geschichte.md) | **Die ganze Geschichte im Detail**, Schritt für Schritt von der Frage bis zum Testergebnis: was wir gemacht haben, warum, wie es funktioniert, was herauskam, auf welche Folie es gehört | zuerst, einmal ganz |
| [02_methoden.md](02_methoden.md) | Wie jede Methode und Architektur funktioniert (CNN, YOLO26-seg, Masken, SAM, Kalman, ungarische Methode, ByteTrack, CoTracker3, Stitching, Triplet-Netz, logistische Regression, Active Learning, Kaplan–Meier, Zwei-Prozess-Modell, Bootstrap), mit Skizzen; 17 Vertiefungen (Formeln, Verluste, Paper-Details); Teil E: die zehn Literaturverfahren nach dem Test | danach, Kapitel für Kapitel |
| [03_metriken.md](03_metriken.md) | Jede Metrik, wie sie berechnet wird, was sie bedeutet, wie gut unsere Werte sind; Ground Truth für Detektor und Tracker; Split und Testprotokoll | vor der Q&A unbedingt |
| [04_versuche.md](04_versuche.md) | Alles, was wir probiert haben, warum, was es brachte, was wir daraus lernen | zum Erzählen der „Reise“ |
| [05_literatur.md](05_literatur.md) | Literaturkarte: was wir übernommen haben, was uns inspiriert hat, welche Alternativen es gibt, ähnliche Probleme in anderen Bereichen | für Intro und „welche Paper?“ |
| [06_fragen.md](06_fragen.md) | **Alle deine 42 Fragen** plus **22 kritische Rückfragen**, **20 neue vom 27.11.**, **11 zu den Folien vom 28.11.** (85–95, mit einer Tabelle: jedes Folienelement → Frage) und **3 zum Ende der Aufenthalte vom 29.11.** (96–98: Regeln, Zensierung in 2125, Flugloch) (65–84: V1b, Trauben-Labels, wofür es funktioniert, Wege, Lucas–Kanade / Observable MT, warum ML, warum kein Klassifikator, S.60, Lizenz, Ungleichgewicht, Bildauswahl, Responsible ML, Seeds, Ursache des Testfehlers, Dauergenauigkeit, zwei Baselines, Werkzeuge, Design, eine Woche mehr, HOTA) (43–64: Test nach dem Test, Überanpassung an V1, Zirkularität von τ, eigener Beitrag, ein Annotator, Dauerbetrieb, …); dazu **6 zum Verfolgen vom 29.11.** (99–104: Detektor und Tracker, Kalman, die zwei Runden, Stitching, geprüfte Verknüpfungen, Schwellen) und **7 zur Wahl** (105–111: warum dieser Detektor und Tracker, jede getestete Wabe einzeln, die Übernahme-Regel) und **3 zu Folie 3** (112–114: Ende zensiert, „selten verdeckt“, warum nicht auf dem Test) und **18 vom 30.11.** (115–132: warum 2125 so zensiert ist, Bienengröße in 2125, Flugloch-Labels und nächste Schritte, AUC des Identitätsnetzes, Bewertung mit Anfängen und Enden, fliegende Bienen, das Räuberei-Experiment von Couvillon, taugt das als Zähler, die Balken auf Folie 2 mit 40-s-Achse und 7 % statt 63 %, Dauer von Val und Test, warum Val nur 30 s, wie zensierte Aufenthalte eingehen, Kaplan–Meier ganz einfach, wie „selten, manchmal, oft verdeckt“ gemessen ist, ab wann man etwas zur Generalisierung sagen könnte, AP50 gegen F1, F1 und AP50 erklärt, warum der zweite Handdurchgang ein Intervall hat), je mit Sprechantwort, Hintergrund, Zahl und Quelle | Q&A-Drill |
| [07_folien_und_verbesserungen.md](07_folien_und_verbesserungen.md) | **Vortrag und Folien:** je Folie ein Abschnitt (§3 Folie 1, §4 Folie 2, §5 Folie 3, §6 Schluss) mit Stichpunkten für die PowerPoint-Notizen, ausführlicher Sprechfassung und dem Warum zu jeder Station; dazu Übungsplan (§1), Zeitplan (§2), Sätze, wenn es hakt (§7), die Geschichte von der Themenwahl bis zum Anteil (§8), was an den Folien noch fehlt und der Auftrag an die Gestaltung (§9), Hintergrund für Rückfragen: V1b, Trauben-Labels, wofür es funktioniert, Wege (§10), fertig? / nächste Schritte (§11) | ab jetzt täglich, laut |
| [08_selbsttest.md](08_selbsttest.md) | Karteikarten zum Abfragen (Antworten zum Aufklappen) | 28.–30.11., jeden Tag einmal |
| [09_zahlen.md](09_zahlen.md) | **Zahlen, die du kennen solltest:** die 15 wichtigsten, dann Daten, Detektor, welche Detektionen der Tracker nutzt, was die Schwellenwerte verändern, Stitching, wie Aufenthalte beginnen und enden, τ und Anteil, Ergebnisse, Fehler | die 15 am 30.11. auswendig; Rest zum Nachschlagen |
| [10_kreuzverhoer.md](10_kreuzverhoer.md) | **Die zehn härtesten Fragen eines anspruchsvollen Prüfers**, je mit ausführlicher Antwort (etwa 1 Minute), Nachfragen, Belegen und „nicht sagen“; dazu drei Reservefragen (Verknüpfungen, geänderte Hauptzahl, warum die Kurve bei 30 s endet) | 30.11. laut; zuerst K1, K2, K3, K5, K6 |

Ausführlichere Antworten zu 13 Fragen, die schon früher kamen (Split-Puffer, Instanzen, Boxen/Masken, naive Baseline, Tracker, Trauben, Testerwartung, Klicks, Masken-Einheitlichkeit, 2125, 5-min-Fenster, Brett-Orte): [../presentation/qa_prep.md](../presentation/qa_prep.md). Die Lernsuite verweist darauf, statt sie zu kopieren.

## Lernplan bis zur Präsentation
| Tag | Was | Ziel |
|---|---|---|
| Do 26.11. | 01 ganz lesen; 07 lesen und die Folienpunkte entscheiden | die Geschichte in eigenen Worten erzählen können |
| Fr 27.11. | 02 und 03; **07 Teil 1 einmal laut** | jede Methode in zwei Sätzen erklären, jede Zahl einordnen |
| Sa 28.11. | 04, 05; erste Generalprobe mit [07 Teil 1](07_folien_und_verbesserungen.md) (15 min, Stoppuhr) | die „Reise“ ohne Folie erzählen |
| So 29.11. | abends 1 h nach [07 §1](07_folien_und_verbesserungen.md): Notizen in PowerPoint, ein grober Durchlauf (passt es in 15 min?), kürzen, Fragen 85–98, Gerüst | Zeit bekannt, Folienfragen in ≤ 30 s |
| Mo 30.11. | mittags ein Lauf mit den ausführlichen Notizen ([07 §1](07_folien_und_verbesserungen.md)), danach kürzen (§2), abends zwei freie Durchläufe; danach die Karten in 08, die noch wackeln | 14 min, ruhig |

## Die Geschichte in zehn Sätzen (auswendig können)
1. **Frage:** Wie lange bleibt eine Honigbiene auf dem Flugbrett, und welcher Anteil der ankommenden Bienen verweilt, statt nur durchzulaufen? Wir messen *wie lange*, nie *was* sie tun.
2. **Warum:** Das Flugbrett ist das Fenster ins Volk, ohne den Stock zu öffnen; wer bleibt, hat einen Grund (Wachen, Fächeln, Abwehr). Bisher werden Ein- und Ausflüge gezählt, nicht Aufenthaltsdauern gemessen.
3. **Daten:** zwei Aufnahmen von Prof. Schutera (2123: 37,5 min, 2125: 10,3 min), 59,94 Bilder pro Sekunde; 2125 ist ein ungesehener Aufbau und nur Test.
4. **Finden:** YOLO26s-seg, auf 40 von Hand gelabelten Bildern feinjustiert, findet Bienen fast so gut wie ein zweiter Durchgang von mir selbst (F1 0,962 vs. 0,968) und überträgt auf 2125 (AP50 0,983 → 0,974); die Baseline ohne Lernen fällt von 0,69 auf 0,30.
5. **Verfolgen:** ByteTrack plus enges Stitching (P1): 44 % der Bienen werden über ihren ganzen Aufenthalt verfolgt. Grenze sind Bienen, die unter anderen verschwinden: 87 % der Identitätsverluste folgen auf eine Verdeckung.
6. **Wahrheit:** 873 Bienen von Hand verfolgt (253 Bienen-Minuten, rund 9 h Klicken), ohne jede Modellhilfe, damit die Bewertung unabhängig bleibt.
7. **Trennen:** Kaplan–Meier mit Zensierung („mindestens so lang“) und ein Zwei-Prozess-Modell liefern τ = 12 s [10, 14]: kürzer = passiert, länger = verweilt.
8. **Ergebnis:** In 2123 verweilen 43 % [41, 45] der 6.512 Ankünfte, in jedem 5-min-Fenster 37–49 %, ohne klaren Verlauf.
9. **Wie gut:** Pro Aufenthalt stimmt das Urteil „verweilt“ in rund 6 von 10 Fällen (F1 0,58–0,72; wer jede Biene „verweilt“ nennt, käme auf 0,38–0,45); der Anteil lag auf einem 60-s-Testclip 24 Punkte zu tief (2123) bzw. 14 zu hoch (2125).
10. **Was bleibt:** Verdeckte Bienen sind die Grenze; nächster Schritt sind Bienen in Trauben einzeln zu labeln. 2125 ist nur ein neuer Aufbau, und dass der Anteil etwas über das Volk sagt, ist unser Vorschlag, nicht belegt.

## Fünf Dinge, die du in der Q&A nie sagen solltest
- „Das Modell ist robust / generalisiert.“ → Ein ungesehener Aufbau, nicht mehr (Entscheidung 28).
- „In 2125 verweilen mehr Bienen.“ → 81 % der Ankünfte sind dort zensiert, vor allem weil die Flugloch-Regel seltener greift ([Frage 97](06_fragen.md#97)); der Unterschied ist kein Befund über Bienen ([qa_prep §11](../presentation/qa_prep.md)).
- „Das Modell erkennt, ob eine Biene in den Stock geht.“ → Nein, das ist eine feste Positionsregel ([Frage 96](06_fragen.md#96)).
- „Die Bienen wachen / fächeln dort.“ → Wir messen Orte und Zeiten, kein Verhalten (Entscheidung 4).
- „Der Anteil ist genau.“ → Auf einem 60-s-Clip lag er bis zu ein Viertel daneben, und auf drei Clips war ein konstantes Raten von 50 % im Mittel nicht schlechter ([06_fragen.md, Frage 30](06_fragen.md#30)).
