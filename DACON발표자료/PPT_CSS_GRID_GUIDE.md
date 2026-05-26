# PPT CSS Grid Layout 가이드라인

> **참조 레퍼런스**
> - [MDN — Common Grid Layouts](https://developer.mozilla.org/en-US/docs/Web/CSS/Guides/Grid_layout/Common_grid_layouts)
> - [Slidev Built-in Layouts](https://sli.dev/builtin/layouts) · [two-cols.vue 소스](https://github.com/slidevjs/slidev/blob/main/packages/client/layouts/two-cols.vue)
> - [Reveal.js Layout](https://revealjs.com/layout/)
> - [Mozilla CSS Grid Playground — fr unit](https://mozilladevelopers.github.io/playground/css-grid/04-fr-unit/)
> - [Designing eLearning and Slides with Grids](https://theelearningcoach.com/media/designing-elearning-with-grids/)

---

## 1. 슬라이드 셸 구조

1920×1080 고정 캔버스. Reveal.js·Slidev 모두 `w-full h-full` + 내부 그리드로 처리.

```css
section.slide {
  width: 1920px;
  height: 1080px;
  overflow: hidden;

  /* 헤더 / 콘텐츠 / 푸터 3행 */
  display: grid;
  grid-template-rows: 72px 1fr 60px;
}
```

| 행 | 크기 | 설명 |
|----|------|------|
| Header | `72px` 고정 | 슬라이드 번호, 섹션명 |
| Body | `1fr` | 남은 공간 **전부** 차지 (= 948px) |
| Footer | `60px` 고정 | 팀명, 페이지 |

> `1fr` = "fraction of available space" (MDN). 고정 행을 먼저 빼고 남은 공간을 비율로 분배한다.

---

## 2. 바디(Body) 내부 그리드

```css
.body {
  padding: 40px 80px;
  display: grid;
  grid-template-rows: auto 2px 1fr;  /* 제목 | 구분선 | 콘텐츠 */
  row-gap: 24px;
}
```

- `auto` — 제목 블록이 텍스트 높이만큼만 차지
- `2px` — 구분선(장식)
- `1fr` — **콘텐츠 영역이 나머지 전부**

---

## 3. 콘텐츠 레이아웃 패턴 (레퍼런스 기반)

### 3-1. 전체 채우기 (단일 콘텐츠)

Reveal.js의 `.r-stretch` 개념 — 슬라이드 내 단 하나의 자식이 남은 수직 공간을 채운다.

```css
.content-area {
  display: grid;
  grid-template-rows: 1fr;   /* 자식 하나가 전체를 차지 */
}
```

---

### 3-2. 2열 분할 (Slidev `two-cols` 패턴)

Slidev `two-cols.vue` 소스: `w-full h-full grid grid-cols-2`

```css
/* 균등 2열 */
.two-cols {
  display: grid;
  grid-template-columns: 1fr 1fr;
  grid-template-rows: 1fr;
  gap: 28px;
  align-items: stretch;    /* 양 열 높이 동일 */
}

/* 비율 변형 */
grid-template-columns: 1fr 3fr;     /* 사이드바 + 본문 (MDN 1:3 패턴) */
grid-template-columns: 1fr 4fr 1fr; /* 사이드바-본문-사이드바 (MDN 1:4:1 패턴) */
grid-template-columns: 1.3fr 1fr;   /* 좌 넓게 */
grid-template-columns: 2fr 1fr;     /* 좌 2배 */
```

---

### 3-3. 헤더 + 2열 하단 (Slidev `two-cols-header` 패턴)

```css
.two-cols-header {
  display: grid;
  grid-template-rows: auto 1fr;        /* 헤더 고정 / 하단 확장 */
  grid-template-columns: 1fr;
}

.two-cols-header .bottom {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 28px;
  align-items: stretch;
}
```

---

### 3-4. 카드 그리드

MDN `auto-fill` 패턴 기반. PPT에서는 반응형 불필요하므로 열 수를 명시.

```css
/* 2×2 카드 — grid-template-rows에 fr 필수 */
.cards-2x2 {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  grid-template-rows: repeat(2, 1fr);   /* ← fr 없으면 카드가 내용 높이만큼만 */
  gap: 20px;
}

/* 1×4 가로 나열 */
.cards-1x4 {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  grid-template-rows: 1fr;
  gap: 16px;
}

/* 1×3 */
.cards-1x3 {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  grid-template-rows: 1fr;
  gap: 20px;
}
```

> **핵심**: `grid-template-rows: repeat(N, 1fr)` — px이나 `auto`를 쓰면 카드가 내용 높이만큼만 자라고 아래 공백이 남는다. (Mozilla fr unit playground 기준)

---

### 3-5. 콘텐츠 + 하단 요약바

```css
.with-summary {
  display: grid;
  grid-template-rows: 1fr auto;   /* 본문 확장 / 요약 고정 */
  gap: 20px;
}
```

---

### 3-6. 3행 분할 (타이틀 + 본문 + 강조)

```css
.three-rows {
  display: grid;
  grid-template-rows: auto 1fr auto;
  /* 타이틀 고정 / 본문 확장 / 강조박스 고정 */
  gap: 16px;
}
```

---

### 3-7. 다이어그램 + 설명 (고정 폭 사이드바)

MDN `grid-template-columns: 10px repeat(2, 1fr)` 혼합 패턴 응용.

```css
.diagram-layout {
  display: grid;
  grid-template-columns: 280px 1fr;   /* 사이드 고정 / 다이어그램 확장 */
  gap: 32px;
  align-items: stretch;
}
```

---

### 3-8. grid-template-areas 명시 (복잡 레이아웃)

MDN 권장 — 복잡한 레이아웃은 이름 기반으로 관리.

```css
.complex-slide {
  display: grid;
  grid-template-columns: 1fr 2fr 1fr;
  grid-template-rows: auto 1fr auto;
  grid-template-areas:
    "header  header   header"
    "sidebar content  aside"
    "footer  footer   footer";
  gap: 20px;
}

.header  { grid-area: header; }
.sidebar { grid-area: sidebar; }
.content { grid-area: content; }
.aside   { grid-area: aside; }
.footer  { grid-area: footer; }
```

---

## 4. fr 단위 규칙 요약 (MDN 기준)

| 표현 | 의미 |
|------|------|
| `1fr 1fr` | 남은 공간을 1:1 분배 |
| `1fr 3fr` | 남은 공간을 1:3 분배 |
| `repeat(4, 1fr)` | 4등분 |
| `200px 1fr` | 200px 고정 후 나머지 전부 |
| `auto 1fr` | 내용 크기 후 나머지 전부 |
| `1fr auto` | 나머지 전부 후 내용 크기 |

> `fr`은 `gap`을 먼저 빼고 나머지를 분배한다. `%`와 달리 overflow가 발생하지 않는다.

---

## 5. Slidev · Reveal.js 레이아웃 대응표

| 슬라이드 타입 | Slidev 레이아웃 | CSS 구현 |
|--------------|----------------|----------|
| 표지 | `cover` | `grid-template-rows: 1fr`, 전체 채움 |
| 기본 | `default` | `grid-template-rows: auto 2px 1fr` |
| 2열 | `two-cols` | `grid-template-columns: 1fr 1fr` |
| 헤더+2열 | `two-cols-header` | `rows: auto 1fr` + 하단 `cols: 1fr 1fr` |
| 이미지+텍스트 | `image-right` | `grid-template-columns: 1fr 1fr` |
| 인용 | `quote` | `grid-template-rows: 1fr`, 수직 가운데 |
| 섹션 구분 | `section` | `grid-template-rows: 1fr`, 중앙 정렬 |
| 전체 화면 | `full` | `w-full h-full`, 단일 셀 |
| 콘텐츠 늘이기 | `.r-stretch` (Reveal) | `flex: 1` 또는 `grid-row: 1fr` |

---

## 6. 타이포그래피 스케일 (1920×1080 기준)

> eLearning Coach 가이드라인: 슬라이드는 화면 전체를 차지하므로 일반 웹보다 큰 폰트를 사용한다.

| 역할 | 크기 | 비고 |
|------|------|------|
| 표지 제목 | 96–120px | 슬라이드 전면 표시 |
| 섹션 제목 (h2) | 48–56px | 슬라이드 상단 |
| 카드 제목 (h3) | 24–28px | 카드·섹션 내 소제목 |
| 본문 | **20–22px** | 리스트, 설명 (최소 20px) |
| 부연 설명 | 17–18px | 보조 텍스트 |
| 레이블·태그 | 12–13px | eyebrow, 배지 |
| 코드·모노 | 14–16px | `pre`, `code` |

---

## 7. 공백 제거 체크리스트

- [ ] 슬라이드 셸: `grid-template-rows: [고정]px 1fr [고정]px` 사용?
- [ ] 바디: `grid-template-rows: auto 2px 1fr` — 콘텐츠가 `1fr`인가?
- [ ] 콘텐츠 영역: `align-items: stretch` (기본값이나 명시 권장)?
- [ ] 카드 그리드: `grid-template-rows` 에 `fr` 단위 사용? (`auto`면 공백 발생)
- [ ] 고정 px 높이 쓴 곳 없는가? (내용이 넘치거나 짧으면 공백 발생)
- [ ] 복잡 레이아웃: `grid-template-areas` 로 명시적 관리?
