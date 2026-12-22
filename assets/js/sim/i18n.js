// AIDU 언어 설정(English): 실제 AIDU 1.0.4를 English로 바꿔 보며 받아 적은 문구로 화면 글자를 바꾼다.
// 페이지 코드는 한국어 그대로 두고, 화면에 그려진 글자 노드를 사전에서 찾아 바꾼다(되돌릴 때는 원문 복원).
// 실제 AIDU도 일부 문구(예: 'Input/Output 컬럼을 선택하여 레이어 설정을 해주세요.')는 한국어로 남아 있고,
// 이 모의고사만의 안내문(모의고사 환경에서는 …)과 문제 패널은 번역하지 않는다.
import { getPrefs, onPrefs } from './prefs.js';

// 레일(왼쪽 메뉴)은 페이지 제목과 영어 이름이 달라(머신러닝 학습 → ML Training / Machine Learning Training) 따로 둔다.
export const RAIL_EN = {
  home: 'Home', import: 'Data Import', analysis: 'Data Analysis', basicinfo: 'Basic Data Analysis', viz: 'Visualization Analysis',
  unsup: 'Unsupervised Analysis', sample: 'Data Sample View', process: 'Data Processing', train: 'Model Training',
  ml: 'ML Training', dl: 'DL Training', use: 'Model Analysis', settings: 'Settings',
};

const D = {
  // 상단 바
  '새로고침': 'Refresh', '데이터 초기화': 'Data Reset', '현재 작업공간:': 'Current Workspace:',
  // 홈
  '새로운 작업 만들기': 'Create New Workspace', '원하는 AI 작업유형에 따라 아래 버튼을 클릭하세요': 'Click the button below according to your desired AI workspace type',
  '테이블 데이터 학습': 'Tabular Data', '텍스트 데이터 학습': 'Text Data', '이미지 데이터 학습': 'Image Data',
  '기존 작업 열기': 'Open Workspace', '최종 수정일 기준': 'Sort by Last Modified', '사용 중': 'In Use', '열기': 'Open',
  // 데이터 가져오기
  '데이터 가져오기': 'Data Import', 'AI 학습에 사용할 데이터를 AIDU 작업공간으로 가져옵니다': 'Import data to be used for AI training into AIDU workspace',
  '로컬에서 가져오기': 'Import from Local', '클릭하거나 파일을 드래그하세요': 'Click or drag files here', '지원 형식: CSV, XLSX, TSV, TXT': 'Supported formats: CSV, XLSX, TSV, TXT',
  '파일 선택': 'Select File', '인코딩': 'Encoding', '구분자': 'Delimiter', 'CP949(한글)': 'CP949 (Korean)', 'EUC-KR(한글)': 'EUC-KR (Korean)',
  '데이터셋 목록': 'Dataset List', '가져온 데이터가 없습니다': 'No datasets', '데이터를 가져오는 중입니다...': 'Importing data...',
  // 공통 카드
  '작업 데이터 선택': 'Select Dataset', '컬럼 선택': 'Select Columns', '모두 해제': 'Clear All', '모두 선택': 'Select All', '분석하기': 'Analyze',
  '데이터 범위': 'Data Range', '데이터가 없습니다': 'No data', '데이터 없음': 'No data', '데이터를 선택하세요': 'Select a dataset',
  // 기초 정보 분석
  '기초 정보 분석': 'Basic Data Analysis', '데이터에 대한 기본적인 통계 정보와 시각화를 제공합니다': 'Provides basic statistical information and visualization for data',
  '분석 설정': 'Analysis Settings', '기초 정보 분석 결과': 'Basic Information Analysis Results', '분석하기 버튼을 클릭하여 데이터를 분석하세요': 'Click the analyze button to analyze data',
  '전체': 'All', '데이터 정보': 'Data Information', '유형': 'Type', '타입': 'Type', '개수': 'Count', '기술통계': 'Statistics', '항목': 'Item', '값': 'Value',
  '분위수': 'Quantiles', '최빈값 (상위 5개)': 'Mode (Top 5)', '빈도': 'Frequency', '비율': 'Ratio', '속성': 'Property',
  '분석 중입니다...': 'Analyzing...',
  // 시각화 분석
  '시각화 분석': 'Visualization Analysis', '다양한 차트와 그래프로 데이터를 시각적으로 분석합니다': 'Analyze data visually through various charts and graphs',
  '시각화 설정': 'Visualization Settings', '시각화 유형': 'Visualization Type', 'Hue 컬럼 선택': 'Select Hue Column', 'X 컬럼 선택': 'Select X Column', 'Y 컬럼 선택': 'Select Y Column',
  '시각화 분석 결과': 'Visualization Analysis Results', '분석하기 버튼을 클릭하여 데이터를 시각화하세요': 'Click the analyze button to visualize data', '시각화 중입니다...': 'Visualizing...',
  '산점도': 'Scatter Plot', '히스토그램': 'Histogram', '박스차트': 'Box Plot', '바차트': 'Bar Chart', '히트맵': 'Heatmap', '분포차트': 'Distribution Plot', '워드클라우드': 'Word Cloud',
  // 비지도학습 분석
  '비지도학습 분석': 'Unsupervised Analysis', '차원축소와 군집분석을 통해 데이터의 숨겨진 패턴을 발견합니다': 'Discover hidden patterns in data through dimensionality reduction and clustering analysis',
  '비지도학습 설정': 'Unsupervised Settings', '비지도 학습 선택': 'Select Unsupervised Learning', '차원축소': 'Dimensionality Reduction', '군집분석': 'Clustering',
  '알고리즘': 'Algorithm', '범주 선택': 'Select Category', '행 범위': 'Row Range', '비지도학습 분석 결과': 'Unsupervised Analysis Results',
  '분석하기 버튼을 클릭하여 비지도학습 분석을 시작하세요': 'Click the analyze button to start unsupervised analysis',
  // 데이터 샘플 보기
  '데이터 샘플 보기': 'Data Sample View', '원본 데이터를 페이지 단위로 조회하고 탐색합니다': 'Query and explore original data in page units',
  '조회 설정': 'Data Sample Settings', '인덱스 표시': 'Display Index Column', '인덱스 컬럼 표시': 'Index Column', '데이터 샘플 결과': 'Data Sample Results',
  '조회하기 버튼을 클릭하여 데이터를 조회하세요': 'Click the query button to view sample data', '조회 중입니다...': 'Querying...', '이동': 'Go',
  // 데이터 가공
  '데이터 가공': 'Data Processing', '결측값 처리, 이상치 처리 등 데이터 전처리를 수행합니다': 'Perform data preprocessing including missing value handling and outlier treatment',
  '가공 설정': 'Processing Settings', '데이터 유형 선택': 'Select Data Type', '데이터 유형': 'Data Type', '데이터 유형을 선택하세요': 'Select a data type',
  '결측값 대체': 'Imputation', '데이터 필터링': 'Data Filtering', 'Scale 조정': 'Scale Adjustment', '데이터 변환': 'Data Transform', 'Regex 추출': 'Regex Extraction',
  '컬럼 삭제': 'Delete Column', '보기': 'Preview', '적용': 'Apply', '통계 정보': 'Statistical Information', '데이터 가공 결과': 'Data Processing Results',
  '보기 버튼을 클릭하여 데이터 가공 결과를 확인하세요': 'Click the preview button to view data processing results',
  '가공데이터 저장': 'Save Processed Data', '저장': 'Save', '다른 이름으로 저장': 'Save As', '덮어쓰기': 'Overwrite',
  '가공 전 행 수': 'Rows Before', '가공 후 행 수': 'Rows After', '제거된 행 수': 'Rows Removed', '결측값이 없습니다': 'No missing values',
  '컬럼을 선택하면 가공 설정이 표시됩니다.': 'Select a column to show the processing settings.', '컬럼을 선택하면 통계 정보가 표시됩니다': 'Select a column to show statistical information',
  '반올림': 'Round', '수동': 'Manual', '삭제': 'Delete', '처리 중입니다...': 'Processing...', '가공이 적용되었습니다.': 'Processing has been applied.',
  // 머신러닝 학습
  '머신러닝 학습': 'Machine Learning Training', '머신러닝 모델을 구성하고 선택한 데이터로 학습을 수행합니다': 'Configure machine learning models and train them with selected data',
  '학습 설정': 'Training Settings', '출력 변수': 'Output Column', '입력 변수': 'Input Column', 'ML 모델 선택': 'Select ML Model', '모델 Parameter 설정': 'Model Parameter Settings',
  '학습 데이터 비율': 'Training Data Ratio', '교차 검증 유형': 'Cross Validation Type', '교차 검증 fold 수': 'Cross Validation Folds', '타겟 데이터 불균형 처리': 'Target Imbalance Handling',
  '이상치 제외 여부': 'Exclude Outliers', '이상치 제외 범위': 'Outlier Exclusion Range', '학습 시작': 'Start Training', '머신러닝 학습 결과': 'Machine Learning Training Results',
  '학습 시작 버튼을 클릭하여 머신러닝 학습을 시작하세요': 'Click the start training button to begin machine learning training',
  '머신러닝 모델을 학습하고 있습니다...': 'Training the machine learning model...', '모델 저장': 'Save Model', 'ML 모델 학습이 완료되었습니다': 'ML model training is complete',
  '변수 영향도 확인': 'Feature Importance', '영향도 결과': 'Importance Results', '결과 보기': 'View Results', '차트 보기': 'View Chart',
  '포함': 'Include', '제외': 'Exclude', '제외 컬럼': 'Excluded Columns', '없음': 'None', '접기': 'Collapse', '학습 파라미터 설정': 'Training Parameter Settings',
  // 딥러닝 학습
  '딥러닝 학습': 'Deep Learning Training', '딥러닝 모델을 구성하고 선택한 데이터로 학습을 수행합니다': 'Configure deep learning models and train them with selected data',
  'Input 컬럼': 'Input Column', 'Output 컬럼': 'Output Column', '인코더 선택': 'Select Encoder', '디코더 선택': 'Select Decoder', '임베딩 크기': 'Embedding Size',
  'FC 레이어 수': 'FC Layers', 'FC 레이어 크기': 'FC Layer Size', '활성함수': 'Activation', '드롭아웃': 'Dropout', '딥러닝 학습 결과': 'Deep Learning Training Results',
  '학습 시작 버튼을 클릭하여 딥러닝 학습을 시작하세요': 'Click the start training button to begin deep learning training',
  '딥러닝 모델을 학습하고 있습니다...': 'Training the deep learning model...', 'DL 모델 학습이 완료되었습니다': 'DL model training is complete',
  // AI 모델 활용
  'AI 모델 활용': 'Model Analysis', '학습된 모델을 활용하여 분석, 예측, 시뮬레이션 등을 수행합니다': 'Use trained models for various purposes such as analysis, prediction, and simulation',
  '활용 설정': 'Analysis Settings', '모델 선택': 'Select Model', '저장된 모델 목록': 'Saved Models', '저장된 모델이 없습니다': 'No saved models', '다운로드': 'Download',
  '모델 삭제': 'Delete Model', '활용 선택': 'Select Analysis Type', '모델 학습 결과': 'Model Training Result', '시뮬레이션': 'Simulation', '예측하기': 'Prediction',
  '모델 정보': 'Model Information', '모델 유형': 'Model Type', '모델 활용 결과': 'Model Analysis Results', '분석 버튼을 클릭하여 모델 활용 결과를 확인하세요': 'Click the analyze button to view model analysis results',
  '예측 데이터 목록': 'Prediction Data List', '시뮬레이션 결과': 'Simulation Results', '시뮬레이션 중입니다...': 'Simulating...', '예측 중입니다...': 'Predicting...',
  '시뮬레이션이 완료되었습니다': 'Simulation is complete', '예측이 완료되었습니다': 'Prediction is complete', '모델이 저장되었습니다': 'Model saved', '모델이 삭제되었습니다': 'Model deleted',
  '입력 피처': 'Input Features', '이름': 'Name', 'numeric': 'numerical', '수치형': 'numerical', '범주형': 'categorical',
  // 모달·알림
  '확인': 'OK', '취소': 'Cancel', '알림': 'Notice', '오류': 'Error', '데이터가 초기화되었습니다.': 'Data has been reset.', '초기화하시겠습니까?': 'Do you want to reset?',
  '작업공간의 가져온 데이터, 가공 데이터, 저장 모델이 모두 삭제됩니다.': 'All imported data, processed data and saved models in the workspace will be deleted.',
  '저장되지 않은 학습 모델': 'Unsaved Trained Model', '최근 학습된 모델이 저장되지 않았습니다.': 'The most recently trained model has not been saved.',
  '지금 이동하면 저장되지 않은 결과가 사라집니다.': 'If you leave now, unsaved results will be lost.', '이동하시겠습니까?': 'Do you want to leave?',
  '입력값을 확인해 주세요.': 'Please check the input values.', '컬럼을 1개 이상 선택하세요.': 'Select at least 1 column.', '컬럼을 2개 이상 선택하세요.': 'Select at least 2 columns.',
  '최대 5개까지 선택할 수 있습니다.': 'You can select up to 5.', '이미 존재하는 모델 이름입니다': 'This model name already exists',
};
const PATTERNS = [
  [/^총 (\d+)$/, 'Total $1'],
  [/^최대 (\d+)$/, 'Max $1'],
  [/^최소 (\d+) \/ 최대 (\d+)$/, 'Min $1 / Max $2'],
  [/^생성:(.*) \/ 변경:(.*)$/, 'Created:$1 / Updated:$2'],
  [/^(\S+) 데이터 외 (\d+)개$/, '$1 Data and $2 others'],
  [/^([\w.\-]+) 데이터$/, '$1 Data'],
  [/^대상 데이터: (.*)$/, 'Target Data: $1'],
  [/^대상 컬럼: (.*)$/, 'Target Column: $1'],
  [/^(.+) 데이터를 가져왔습니다\.$/, '$1 data has been imported.'],
  [/^(.+) 파일이 저장되었습니다\.$/, '$1 file has been saved.'],
  [/^(.+) 모델을 삭제하시겠습니까\?$/, 'Do you want to delete the $1 model?'],
  [/^(.+) 컬럼을 삭제하시겠습니까\?$/, 'Do you want to delete the $1 column?'],
  [/^(.+) 컬럼이 삭제되었습니다\.$/, '$1 column has been deleted.'],
];

export function tr(s) {
  const k = s.trim();
  if (!k || !/[가-힣]/.test(k)) return null;
  if (Object.prototype.hasOwnProperty.call(D, k)) return s.replace(k, D[k]);
  for (const [re, out] of PATTERNS) if (re.test(k)) return s.replace(k, k.replace(re, out));
  return null;
}

const orig = new WeakMap(); // 바꾼 글자 노드 → 한국어 원문
const done = new WeakMap(); // 바꾼 글자 노드 → 바꿔 넣은 영어(내가 바꾼 변화는 다시 처리하지 않게)
const origAttr = new WeakMap();
const SKIP = '.a-rail, .qd, svg, script, style, textarea, [data-noi18n]';
const ROOTS = '.aidu, .a-modal-back, .dd-list, #a-toasts';
const ATTRS = ['title', 'placeholder'];

function translateTree(node) {
  if (node.nodeType === 3) { translateText(node); return; }
  if (node.nodeType !== 1 || node.closest(SKIP)) return;
  const w = document.createTreeWalker(node, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
    acceptNode: n => (n.nodeType === 1 && n.matches(SKIP) ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT),
  });
  for (let n = node; n; n = w.nextNode()) {
    if (n.nodeType === 3) translateText(n);
    else for (const a of ATTRS) {
      const v = n.getAttribute(a); if (!v) continue;
      const t = tr(v); if (t == null) continue;
      if (!origAttr.has(n)) origAttr.set(n, {});
      origAttr.get(n)[a] = v; n.setAttribute(a, t);
    }
  }
}
function translateText(n) {
  const p = n.parentElement; if (!p || p.closest(SKIP)) return;
  const t = tr(n.data); if (t == null) return;
  orig.set(n, n.data); done.set(n, t); n.data = t;
}
function restoreTree(root) {
  const w = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT);
  for (let n = root; n; n = w.nextNode()) {
    if (n.nodeType === 3) { if (orig.has(n)) { if (done.get(n) === n.data) n.data = orig.get(n); orig.delete(n); done.delete(n); } }
    else if (origAttr.has(n)) { for (const [a, v] of Object.entries(origAttr.get(n))) n.setAttribute(a, v); origAttr.delete(n); }
  }
}

let obs = null;
function start() {
  document.querySelectorAll(ROOTS).forEach(translateTree);
  if (obs) return;
  obs = new MutationObserver(muts => {
    for (const m of muts) {
      if (m.type === 'characterData') { const n = m.target; if (done.get(n) === n.data) continue; orig.delete(n); done.delete(n); translateText(n); continue; }
      for (const n of m.addedNodes) {
        if (n.nodeType === 1 && !n.matches(ROOTS) && !n.closest(ROOTS)) { n.querySelectorAll && n.querySelectorAll(ROOTS).forEach(translateTree); continue; }
        if (n.nodeType === 3 && !(n.parentElement && n.parentElement.closest(ROOTS))) continue;
        translateTree(n);
      }
      if (m.type === 'attributes' && ATTRS.includes(m.attributeName) && m.target.closest(ROOTS)) {
        const v = m.target.getAttribute(m.attributeName), t = v && tr(v);
        if (t != null) { if (!origAttr.has(m.target)) origAttr.set(m.target, {}); origAttr.get(m.target)[m.attributeName] = v; m.target.setAttribute(m.attributeName, t); }
      }
    }
  });
  obs.observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ATTRS });
}
function stop() {
  if (obs) { obs.disconnect(); obs = null; }
  document.querySelectorAll(ROOTS).forEach(restoreTree);
}

export const isEn = () => getPrefs().lang === 'en';
// 설정 모달처럼 우리가 직접 그리는 글자: 두 언어를 함께 넘긴다
export const L = (ko, en) => (isEn() ? en : ko);

let cur = null;
export function initI18n() {
  const sync = p => { if (p.lang === cur) return; cur = p.lang; if (p.lang === 'en') start(); else stop(); };
  sync(getPrefs());
  onPrefs(sync);
}
