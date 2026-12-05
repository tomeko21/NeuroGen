# System BCI-GenAI w czasie rzeczywistym

> **Główny cel:** Stworzenie systemu czasu rzeczywistego, który na podstawie sygnałów mózgowych (EEG) oraz ruchu (IMU) estymuje stan emocjonalny użytkownika i na żywo dopasowuje do niego atmosferę generowanej sceny wizualnej w formie płynnej animacji.

---

### Spis treści
- [1. Streszczenie projektu](#1-streszczenie-projektu)
- [2. Potencjalne zastosowania i tryby działania](#2-potencjalne-zastosowania-i-tryby-działania)
- [3. Zarys modelowania stanu emocjonalnego](#3-zarys-modelowania-stanu-emocjonalnego)
- [4. Ogólna architektura systemu](#4-ogólna-architektura-systemu)
  - [Założenia technologiczne (wstępne)](#założenia-technologiczne-wstępne)
- [5. Harmonogram realizacji](#5-harmonogram-realizacji)
  - [Moduł 1: Zbieranie danych i odszumianie sygnału (EEG + IMU)](#moduł-1-zbieranie-danych-i-odszumianie-sygnału-eeg--imu)
  - [Moduł 2: Estymacja stanu emocjonalnego](#moduł-2-estymacja-stanu-emocjonalnego)
  - [Moduł 3: Generowanie i adaptacja wizualizacji (GenAI)](#moduł-3-generowanie-i-adaptacja-wizualizacji-genai)
  - [Moduł 4: Aplikacja i integracja systemu (Python + FastAPI + React)](#moduł-4-aplikacja-i-integracja-systemu-python--fastapi--react)
  
- [6. Podstawy teoretyczne (fale EEG) i materiały źródłowe](#6-podstawy-teoretyczne-fale-eeg-i-materiały-źródłowe)

---

## 1. Streszczenie projektu

Projekt łączy interfejsy mózg-komputer (**BCI**) z generatywną sztuczną inteligencją (**GenAI**). Zadaniem systemu jest nieinwazyjne odczytywanie stanu emocjonalnego użytkownika w czasie rzeczywistym i przekładanie go na płynne zmiany klimatu obrazu (np. oświetlenia, kolorystyki, dynamiki sceny) bez konieczności używania tradycyjnych kontrolerów.

Projekt składa się z trzech głównych etapów:
1. Zbudowanie podstawowych fundamentów aplikacji i połączenie ze sprzętem.
2. Uruchomienie pełnej pętli przetwarzania i generowania w czasie rzeczywistym.
3. Dopracowanie płynności całego przepływu oraz uniwersalnej kalibracji pod różnych użytkowników.

---

## 2. Potencjalne zastosowania i tryby działania

System ma charakter modułowy, dzięki czemu można go wykorzystać na kilka sposobów. Docelowo obrana zostanie jedna z poniższych ścieżek:

- **Odzwierciedlanie emocji na żywo:** Wizualizacja aktualnego stanu użytkownika w czasie rzeczywistym, np. jako narzędzie do obrazowania stanów afektywnych, interaktywna sztuka generatywna lub wsparcie w badaniach nad percepcją.
- **Regulacja emocjonalna:** Działanie odwrotne do aktualnego stanu, np. gdy system wykryje podwyższony stres lub pobudzenie, stopniowo modyfikuje scenerię w stronę spokojniejszej i bardziej kojącej, pomagając użytkownikowi się wyciszyć.
- **Adaptacyjne środowiska wirtualne:** Dynamiczne dostosowywanie tła lub atmosfery otoczenia (np. w aplikacjach relaksacyjnych, grach lub środowiskach VR) do samopoczucia odbiorcy lub w celu maksymalizacji wrażeń.

---

## 3. Zarys modelowania stanu emocjonalnego

*(Ogólny zarys — dokładny zestaw branych pod uwagę stanów oraz zależności w pasmach fal mózgowych zostaną ustalone po przeprowadzeniu pierwszych testów na 8-kanałowym czepku BrainAccess MINI).*

- **Model reprezentacji:** Zamiast sztywnego podziału na izolowane emocje, stan użytkownika będzie opisywany jako jednoczesna predykcja (regresja wielowyjściowa) w skali 0–100 na czterech powiązanych ze sobą osiach/spektrach (uszeregowanych od najprostszych do najtrudniejszych w detekcji EEG):
  - **Odpoczynek – Skupienie** *(oś poznawcza — najwyższa czytelność sygnału dzięki wyraźnym zmianom w pasmach Alpha i Beta)*,
  - **Stres – Spokój** *(oś napięcia — oparta m.in. na poziomie szybkiego pasma High Beta względem Alpha)*,
  - **Zmęczenie – Energia** *(oś witalności — bazująca na relacji fal wolnych Theta/Low Alpha do pasm szybkich)*,
  - **Smutek – Radość** *(oś walencji emocjonalnej — najbardziej wymagająca, oparta m.in. na asymetrii czołowej FAA oraz różnicach w poziomie pobudzenia)*.
- **Kalibracja indywidualna:** Ze względu na różnice w sygnale EEG między różnymi osobami, a nawet u tej samej osoby w różnym czasie, system będzie zawierał krótką sesję kalibracyjną przed właściwym działaniem, pozwalającą dopasować punkt odniesienia do konkretnej osoby.
- **Przełożenie na obraz:** Wyznaczone wartości ze wszystkich czterech osi będą jednocześnie osadzane jako wagi w kontekście zadanego przez użytkownika promptu bazowego (np. stała sceneria: „las nad jeziorem”, zmienny klimat: słoneczny, energetyczny i spokojny vs burzowy, mroczny i przygnębiający).

---

## 4. Ogólna architektura systemu

System podzielony jest na dwa główne środowiska: narzędzie do zbierania danych i strojenia algorytmów z wykorzystaniem kamery (Python) oraz aplikację realizującą gotowy przepływ w czasie rzeczywistym.

```mermaid
flowchart LR
    HW[Opaska BrainAccess MINI<br/>EEG + IMU]
    CAM[Kamera]

    subgraph Research [Środowisko badawcze - Offline]
        PY[Python + OpenCV<br/>Zbieranie danych i detekcja mrugnięć]
    end

    subgraph App [Aplikacja główna - Czas rzeczywisty]
        subgraph Backend [Backend FastAPI]
            M1[Moduł 1<br/>Akwizycja i odszumianie] --> M2[Moduł 2<br/>Kalibracja i estymacja]
            M2 --> M3[Moduł 3<br/>Generowanie GenAI]
        end
        UI[Frontend React<br/>Kalibracja + Animacja]
        M2 <-->|WebSockets| UI
        M3 -->|Strumień klatek| UI
    end

    HW -->|SDK| PY
    CAM -->|OpenCV| PY
    HW -->|SDK| M1
```

### Założenia technologiczne (wstępne)
- **Sprzęt:** Opaska EEG + IMU **BrainAccess MINI** oraz kamera internetowa (wykorzystywana na etapie zbierania danych do wykrywania mrugnięć).
- **Narzędzie badawcze i akwizycyjne (Python + OpenCV):** Osobna aplikacja w Pythonie służąca do rejestrowania sesji treningowych, synchronizacji sygnału EEG z detekcją mrugnięć z kamery oraz kalibracji metod odszumiania artefaktów okoruchowych i modeli emocji.
- **Aplikacja główna – Backend (Python + FastAPI):** Działający w czasie rzeczywistym pipeline realizujący odszumianie sygnału, krótką kalibrację pod konkretnego użytkownika, estymację emocji oraz sterowanie modelem generatywnym.
- **Generowanie obrazu (GenAI):** Szybkie modele dyfuzyjne czasu rzeczywistego oparte o **LCM** z adapterem **LCM-LoRA** (pozwalającym na elastyczny dobór modelu bazowego pod wybrany styl wizualny) oraz opcjonalnie **SD Turbo**. Płynna animacja realizowana jest przez dwa mechanizmy:
  - **Interpolację w przestrzeni CLIP:** Ciągłe mieszanie wektorów opisujących skrajne stany emocjonalne na podstawie aktualnego wyniku (0–100), co płynnie zmienia klimat sceny.
  - **Zakotwiczoną pętlę image-to-image:** Generowanie każdej kolejnej klatki na bazie poprzedniej z niewielkim dodatkiem szumu oraz stałym odniesieniem do obrazu bazowego, dzięki czemu animacja zachowuje spójną kompozycję i nie degraduje się w czasie.
- **Interfejs użytkownika – Frontend (React):** Aplikacja webowa przeprowadzająca użytkownika przez szybką sesję kalibracyjną, prezentująca status połączenia z opaską, umożliwiająca wpisanie sceny bazowej oraz wyświetlająca generowaną animację na żywo.

---

## 5. Harmonogram realizacji

> **Założenie architektoniczne:** W 1 etapie system działa w trybie bez ograniczeń czasowych (użytkownik może chwilę poczekać na predykcję cech i wygenerowanie obrazu - oczywiście bez przesadnego oczekiwania). Przejście na pełne przetwarzanie w czasie rzeczywistym nastąpi w 2 etapie, a skalowanie pod wielu użytkowników i optymalizacja płynności to etap 3.

---

### Moduł 1: Zbieranie danych i odszumianie sygnału (EEG + IMU)
*Odbieranie sygnału z opaski BrainAccess MINI, oznaczanie i wygładzanie artefaktów oraz wyznaczanie indywidualnych punktów odniesienia (baseline'ów).*

<details open>
<summary><strong>Etap 1: Połączenie ze sprzętem i modele odszumiające (offline)</strong></summary>
<blockquote>

- Nawiązanie stabilnego połączenia z opaską **BrainAccess MINI** (EEG + IMU) przez SDK.
- Opracowanie algorytmu rozpoznającego i etykietującego szumy na podstawie zsynchronizowanych znaczników czasu oraz wygładzanie ich, żeby brały one udział w predyckji ale z mniejsza wagą.
- Testy architektur sekwencyjnych (np. **CNN 1D**, **LSTM**) w celu uchwycenia kontekstu czasowego sygnału.
- Wyznaczenie zestawu bazowych punktów odniesienia (**baseline'ów**) dla pojedynczego użytkownika.
- **Dokumentacja badawcza (Jupyter Notebooks):** przygotowanie notebooka eksperymentalnego (pokazującego tok rozumowania i kolejne próby) oraz czystego notebooka podsumowującego finalny model odszumiający.

</blockquote>
</details>

<details>
<summary><strong>Etap 2: Optymalizacja odszumiania pod czas rzeczywisty</strong></summary>
<blockquote>

- Dostosowanie algorytmów detekcji, wygładzania artefaktów i wyznaczania cech do działania w czasie rzeczywistym bez zauważalnych opóźnień.
- Przetwarzanie całego potoku sygnału jednocześnie (w oknach przesuwnych) zamiast analizy z zapisanych artefaktów.

</blockquote>
</details>

---

### Moduł 2: Estymacja stanu emocjonalnego
*Przewidywanie ciągłego stanu użytkownika (skala 0–100) na podstawie oczyszczonego sygnału EEG oraz indywidualnej kalibracji.*

<details open>
<summary><strong>Etap 1: Wstępna estymacja na oczyszczonych danych</strong></summary>
<blockquote>

- Trening i ewaluacja modelu na oczyszczonych danych z Modułu 1 w celu możliwie dokładnego przewidywania stanu emocjonalnego (0–100), bez narzucania limitów czasu obliczeń dal wybranych emocji.

</blockquote>
</details>

<details>
<summary><strong>Etap 2: Sesja kalibracyjna i predykcja na żywo</strong></summary>
<blockquote>

- Zaprojektowanie i wdrożenie procedury kalibracji wyznaczającej aktualne baseline'y użytkownika przed rozpoczęciem właściwej sesji.
- Uruchomienie predykcji stanu emocjonalnego w czasie rzeczywistym na bieżącym strumieniu danych z Modułu 1.

</blockquote>
</details>

<details>
<summary><strong>Etap 3: Kalibracja i walidacja na wielu użytkownikach</strong></summary>
<blockquote>

- Przetestowanie i dopracowanie mechanizmu kalibracji oraz estymacji na grupie różnych użytkowników (zapewnienie stabilności działania mimo różnic osobniczych w sygnale EEG).

</blockquote>
</details>

---

### Moduł 3: Generowanie i adaptacja wizualizacji (GenAI)
*Przekładanie wyniku stanu emocjonalnego (0–100) oraz promptu bazowego na spójną animację w czasie rzeczywistym.*

<details open>
<summary><strong>Etap 1: Uruchomienie modelu i generowanie pojedynczego obrazu</strong></summary>
<blockquote>

- Uruchomienie lokalnego modelu generatywnego i przygotowanie obsługi embeddingów dla zadanego promptu bazowego oraz stanu emocjonalnego.
- Generowanie **pojedynczego obrazka** na żądanie (tryb statyczny / *generuj ponownie*, bez animacji).

</blockquote>
</details>

<details>
<summary><strong>Etap 2: Interpolacja CLIP i generowanie w pętli</strong></summary>
<blockquote>

- **Podmoduł – LCM z LCM-LoRA:** uruchomienie lokalnego środowiska dla modelu **LCM** z adapterem **LCM-LoRA** (oraz opcjonalnie **SD Turbo**) i przetestowanie płynnego przechodzenia między skrajnymi stanami poprzez interpolację embeddingów w przestrzeni CLIP dla przykładowych scenerii bazowych.
- **Podmoduł – Zakotwiczona pętla image-to-image:** zbudowanie generowania w pętli, w którym kolejne klatki płynnie modyfikują klimat sceny w odpowiedzi na bieżący stan z Modułu 2.

</blockquote>
</details>

<details>
<summary><strong>Etap 3: Płynność wizualna i stabilność długich sesji</strong></summary>
<blockquote>

- Optymalizacja czasu generowania pojedynczej klatki w celu uzyskania maksymalnej płynności animacji.
- Zapobieganie degradacji obrazu lub utracie pierwotnej kompozycji sceny bazowej podczas długotrwałego działania pętli *image-to-image*.

</blockquote>
</details>

---

### Moduł 4: Aplikacja i integracja systemu (Python + FastAPI + React)
*Narzędzie badawcze do gromadzenia zbioru danych oraz docelowa aplikacja webowa spinająca cały przepływ.*

<details open>
<summary><strong>Etap 1: Aplikacja zbierająca dane oraz szkielet Web App</strong></summary>
<blockquote>

- **Podmoduł 4.1 (Aplikacja badawcza w Pythonie):** narzędzie łączące opaskę z kamerą (**OpenCV** do wykrywania mrugnięć), działające na **wspólnym zegarze** do precyzyjnego timestampowania pakietów EEG/IMU i zdarzeń z kamery. Aplikacja wyświetla również bodźce (np. klipy wideo, dźwięk, zadania poznawcze) i zbiera ocenę na suwaku (0–100) jako etykiety, zapisując lokalnie gotowy dataset.
- **Podmoduł 4.2 (Aplikacja webowa – React + FastAPI):** zbudowanie podstawowego backendu i frontendu umożliwiającego przesyłanie danych, symulowanie działania modeli oraz podgląd przepływu całego systemu (w trybie testowym).

</blockquote>
</details>

<details>
<summary><strong>Etap 2: Pełna integracja pipeline'u w czasie rzeczywistym</strong></summary>
<blockquote>

- Spięcie wszystkich wyuczonych modeli i algorytmów (odszumianie, kalibracja, estymacja, generowanie klatek) w jeden spójny potok czasu rzeczywistego wewnątrz aplikacji **FastAPI + React**.

</blockquote>
</details>

<details>
<summary><strong>Etap 3: Optymalizacja procesów i testy obciążeniowe (GPU/RAM)</strong></summary>
<blockquote>

- Testy stabilności i profilowanie zużycia pamięci **GPU (VRAM)** oraz **RAM** (docelowe środowisko: **32–48 GB RAM**), aby wszystkie moduły działały jednocześnie bez zacięć i wycieków pamięci.
- Izolacja procesów/wątków akwizycji EEG od obliczeń na GPU, gwarantująca brak gubienia pakietów z opaski pod pełnym obciążeniem.

</blockquote>
</details>


---

## 6. Podstawy teoretyczne (fale EEG) i materiały źródłowe

### Charakterystyka pasm fal mózgowych
Analiza stanu emocjonalnego i psychofizycznego w sygnale EEG opiera się głównie na zmianach mocy widmowej (PSD) oraz asymetrii międzypółkulowej w poszczególnych pasmach częstotliwości:

| Pasmo | Zakres częstotliwości | Typowy stan psychofizyczny i znaczenie w projekcie |
| :--- | :--- | :--- |
| **Delta ($\delta$)** | 0,5 – 4 Hz | Głęboki sen; w stanie czuwania silnie powiązane z artefaktami ruchowymi i mruganiem. |
| **Theta ($\theta$)** | 4 – 8 Hz | Senność, zmęczenie, głębokie wyciszenie, ale też obciążenie pamięci roboczej. |
| **Alpha ($\alpha$)** | 8 – 13 Hz | Relaks, stan spoczynkowy (szczególnie przy zamkniętych oczach); kluczowe do wyznaczania asymetrii czołowej (*Frontal Alpha Asymmetry – FAA*) związanej z walencją emocji. |
| **Beta ($\beta$)** | 13 – 30 Hz | Aktywne myślenie, skupienie, czujność, ale w wyższych zakresach również napięcie i stres. |
| **Gamma ($\gamma$)** | > 30 Hz | Wysokie zaangażowanie poznawcze i przetwarzanie bodźców sensorycznych (podatne na artefakty mięśniowe EMG). |

### Materiały, dokumentacja i literatura *(sekcja rozwijana w trakcie prac)*
* **Dokumentacja sprzętowa i biblioteki:**
* **Zbiory danych referencyjnych (do testów porównawczych):**
* **Artykuły naukowe:**
