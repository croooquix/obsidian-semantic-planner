import { Plugin, PluginSettingTab, App, Setting, Notice, WorkspaceLeaf, TFile } from 'obsidian';
import { SemanticNavigatorView, SEMANTIC_NAVIGATOR_VIEW } from './view';
import { pipeline, env } from '@xenova/transformers';
import {
    createEmptyEmbeddingCache,
    persistCacheSafely,
    processDocumentsWithCache,
    type DocumentSource,
    type EmbeddingCacheState,
    type EmbeddingConfig,
} from './embedding-cache';

// Obsidian 일렉트론 브라우저 환경에서 로컬 파일 시스템 탐색 에러를 방지하기 위해 설정
env.allowLocalModels = false;
// WASM 엔진 파일을 로컬이 아닌 CDN에서 가져오도록 강제 지정
// (esbuild가 RUNNING_LOCALLY=true로 판정하여 로컬 경로를 잡는 것을 방지)
if (env.backends?.onnx?.wasm) {
    env.backends.onnx.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/';
    // 옵시디언 플러그인 샌드박스에서는 new Worker()를 직접 호출할 수 없으므로
    // Worker 프록시를 끄고 싱글스레드 모드로 강제
    env.backends.onnx.wasm.proxy = false;
    env.backends.onnx.wasm.numThreads = 1;
}

// 플러그인 설정 인터페이스 정의
interface AnchorSetting {
    name: string;
    description: string;
}

interface SemanticPlannerSettings {
    anchors: AnchorSetting[];
    similarityThreshold: number;
    edgeSimilarityThreshold: number; // 캔버스 연결선 임계값
    maxEdgeDegree: number; // 노드 당 최대 엣지 연결 개수
    canvasFilename: string; // 출력할 캔버스 파일명
    kmeansK: number;
}

const DEFAULT_SETTINGS: SemanticPlannerSettings = {
    anchors: [
        { name: "LinkedIn", description: "Academic major knowledge, career portfolio expansion, job competency. Data, recommendation, lab, seminar, paper reading, internship, interview preparation, tech log" },
        { name: "Threads", description: "Short-breath thoughts, fragmented inspiration, social, reading logs, essays. Philosophy, reviews, casual doodles, personal reflections" },
        { name: "Blog", description: "Informative archiving, long-form content, information search, troubleshooting. Health management, debugging, error resolution logs" }
    ],
    similarityThreshold: 0.82,
    edgeSimilarityThreshold: 0.88,
    maxEdgeDegree: 3,
    canvasFilename: "Semantic_Board.canvas",
    kmeansK: 4
};

type PersistedPluginData = Partial<SemanticPlannerSettings> & {
    embeddingCache?: unknown;
};

const DOCUMENT_EMBEDDING_CONFIG: EmbeddingConfig = {
    modelId: 'Xenova/multilingual-e5-small',
    engineVersion: 'transformers-js-2.17.2',
    preprocessingVersion: 1,
    dimensions: 384,
    inputPrefix: 'passage: ',
    pooling: 'mean',
    normalize: true,
};

// 코사인 유사도 함수
const cosineSimilarity = (v1: number[], v2: number[]): number => {
    let dotProduct = 0;
    let normA = 0;
    let normB = 0;
    for (let i = 0; i < v1.length; i++) {
        dotProduct += v1[i] * v2[i];
        normA += v1[i] * v1[i];
        normB += v2[i] * v2[i];
    }
    return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
};

// 정규표현식을 이용한 옵시디언 마크다운 정제 함수
const cleanText = (text: string): string => {
    return text
        .replace(/```[\s\S]*?```/g, '') // 코드 블록 제거
        .replace(/\[\[.*?\]\]/g, '')     // 위키링크 마커 제거
        .replace(/[#*`_\[\]]/g, '')     // 기타 마크다운 기호 제거
        .replace(/\s+/g, ' ')           // 연속된 공백 축소
        .trim();
};

export interface BucketItem {
    name: string;
    path: string;
    vector: number[];
    similarity: number;
}

export default class SemanticPlannerPlugin extends Plugin {
    settings!: SemanticPlannerSettings;
    extractor: any = null;
    lastCanvasData: { [key: string]: BucketItem[] } | null = null;
    embeddingCache: unknown = createEmptyEmbeddingCache();
    dirtyPaths = new Set<string>();

    // 플러그인 로드 시
    async onload() {
        console.log('Loading Semantic Planner plugin...');
        await this.loadSettings();

        this.registerEvent(this.app.vault.on('modify', file => {
            if (file instanceof TFile && file.extension === 'md') {
                this.dirtyPaths.add(file.path);
            }
        }));

        this.registerEvent(this.app.vault.on('rename', file => {
            if (file instanceof TFile && file.extension === 'md') {
                this.dirtyPaths.add(file.path);
            }
        }));

        // 설정 탭 등록
        this.addSettingTab(new SemanticPlannerSettingTab(this.app, this));

        // 리본 아이콘 추가
        this.addRibbonIcon('layout-dashboard', 'Generate Semantic Canvas', async () => {
            await this.generateSemanticCanvas();
        });

        // 사이드바 토글 리본 아이콘 추가
        this.addRibbonIcon('list', 'Open Semantic Navigator', async () => {
            this.activateView();
        });

        // 캔버스 생성 명령어
        this.addCommand({
            id: 'generate-semantic-canvas',
            name: 'Generate Semantic Canvas',
            callback: async () => {
                await this.generateSemanticCanvas();
            }
        });

        // 사이드바 열기 명령어
        this.addCommand({
            id: 'open-semantic-navigator',
            name: 'Open Semantic Navigator',
            callback: () => {
                this.activateView();
            }
        });

        // 뷰 등록
        this.registerView(SEMANTIC_NAVIGATOR_VIEW, (leaf) => new SemanticNavigatorView(leaf, this));
    }

    async activateView() {
        const { workspace } = this.app;

        let leaf: WorkspaceLeaf | null = null;
        const leaves = workspace.getLeavesOfType(SEMANTIC_NAVIGATOR_VIEW);

        if (leaves.length > 0) {
            leaf = leaves[0];
        } else {
            leaf = workspace.getRightLeaf(false);
            await leaf?.setViewState({ type: SEMANTIC_NAVIGATOR_VIEW, active: true });
        }

        if (leaf) {
            workspace.revealLeaf(leaf);
        }
    }

    onunload() {
        console.log('Semantic Planner plugin unloaded.');
    }

    async loadSettings() {
        try {
            const loaded = await this.loadData() as PersistedPluginData | null;
            const { embeddingCache, ...settings } = loaded ?? {};
            this.settings = Object.assign({}, DEFAULT_SETTINGS, settings);
            this.embeddingCache = embeddingCache ?? createEmptyEmbeddingCache();
        } catch (error) {
            console.error('Failed to load Semantic Planner data. Resetting cache.', error);
            this.settings = { ...DEFAULT_SETTINGS };
            this.embeddingCache = createEmptyEmbeddingCache();
            new Notice('Semantic Planner cache could not be read and will be rebuilt.');
        }
    }

    async saveSettings() {
        await this.saveData({
            ...this.settings,
            embeddingCache: this.embeddingCache,
        });
    }

    async saveEmbeddingCacheSafely(cache: EmbeddingCacheState) {
        this.embeddingCache = cache;
        const saved = await persistCacheSafely(cache, async value => {
            await this.saveData({
                ...this.settings,
                embeddingCache: value,
            });
        });

        if (!saved) {
            console.error('Failed to persist the Semantic Planner embedding cache.');
            new Notice('Embedding cache could not be saved. Canvas generation will continue.');
        }
    }

    // 병목 확인용 시간 측정

    // 임베딩 추출기 모델을 싱글톤 형태로 확보
    async getExtractor() {
        let start, end;
        if (!this.extractor) {
            start = performance.now();

            new Notice('Initializing local AI model (may take 1-2 minutes on first run)...');
            this.extractor = await pipeline(
                'feature-extraction',
                DOCUMENT_EMBEDDING_CONFIG.modelId,
            );
            new Notice('AI model loaded successfully!');

            end = performance.now();
            console.log(`Extractor initialization time(cold start): ${end - start} ms`);
        }
        return this.extractor;
    }

    // 메인 비즈니스 로직: 문서들을 분석하고 커스텀 앵커별로 배치하여 캔버스 파일 생성
    async generateSemanticCanvas() {
        const totalStart = performance.now();

        const timings = {
            getExtractor: 0,
            scan: 0,
            read: 0,
            preprocess: 0,
            embedDocuments: 0,
            embedAnchors: 0,
            classify: 0,
            layout: 0,
            pairwiseSimilarity: 0,
            edgeBuild: 0,
            serialize: 0,
            canvasWrite: 0,
            indexBuild: 0,
            indexWrite: 0,
            total: 0
        };

        const stats = {
            scannedFiles: 0,
            embeddedDocuments: 0,
            skippedDocuments: 0,
            anchorCount: 0,
            classificationComparisons: 0,
            pairComparisons: 0,
            edgeCandidates: 0,
            canvasEdges: 0,
            cacheFastHits: 0,
            cacheContentHits: 0,
            newDocumentEmbeddings: 0,
            repairedCacheEntries: 0,
            removedCacheEntries: 0
        };

        try {
            // 1. Markdown 파일 탐색
            let start = performance.now();
            const mdFiles = this.app.vault.getMarkdownFiles();
            timings.scan = performance.now() - start;

            stats.scannedFiles = mdFiles.length;

            if (mdFiles.length === 0) {
                await this.saveEmbeddingCacheSafely(createEmptyEmbeddingCache());
                new Notice('No Markdown files found in the vault to analyze.');
                return;
            }

            new Notice(`Analyzing ${mdFiles.length} notes semantically...`);

            start = performance.now();
            const extractor = await this.getExtractor();
            timings.getExtractor = performance.now() - start;

            // 2. 각 문서 텍스트 정제 및 증분 임베딩 연산
            const documentSources: DocumentSource[] = [];
            const documentNames = new Map<string, string>();

            for (const file of mdFiles) {
                start = performance.now();
                const rawText = await this.app.vault.read(file);
                timings.read += performance.now() - start;

                start = performance.now();
                const cleaned = cleanText(rawText);
                timings.preprocess += performance.now() - start;

                if (cleaned.length < 10) {
                    stats.skippedDocuments++;
                    continue;
                }

                documentSources.push({
                    path: file.path,
                    content: cleaned,
                    mtime: file.stat.mtime,
                    size: file.stat.size,
                });
                documentNames.set(file.path, file.basename);
            }

            const dirtyPaths = new Set(this.dirtyPaths);
            dirtyPaths.forEach(path => this.dirtyPaths.delete(path));

            let cacheResult;
            try {
                cacheResult = await processDocumentsWithCache({
                    documents: documentSources,
                    cache: this.embeddingCache,
                    config: DOCUMENT_EMBEDDING_CONFIG,
                    preprocess: value => value,
                    dirtyPaths,
                    embedder: {
                        embed: async input => {
                            const embeddingStart = performance.now();
                            const output = await extractor(input, {
                                pooling: DOCUMENT_EMBEDDING_CONFIG.pooling,
                                normalize: DOCUMENT_EMBEDDING_CONFIG.normalize,
                            });
                            timings.embedDocuments += (
                                performance.now() - embeddingStart
                            );
                            return Float32Array.from(
                                output.data as ArrayLike<number>,
                            );
                        },
                    },
                });
            } catch (error) {
                dirtyPaths.forEach(path => this.dirtyPaths.add(path));
                throw error;
            }

            await this.saveEmbeddingCacheSafely(cacheResult.cache);

            const documents: {
                name: string;
                path: string;
                vector: number[];
            }[] = [];

            for (const cachedDocument of cacheResult.documents) {
                const name = documentNames.get(cachedDocument.path);
                if (!name) {
                    continue;
                }

                documents.push({
                    name,
                    path: cachedDocument.path,
                    vector: Array.from(cachedDocument.vector),
                });
            }

            stats.embeddedDocuments = documents.length;
            stats.cacheFastHits = cacheResult.stats.fastHits;
            stats.cacheContentHits = cacheResult.stats.contentHits;
            stats.newDocumentEmbeddings = cacheResult.stats.embedded;
            stats.repairedCacheEntries = cacheResult.stats.repaired;
            stats.removedCacheEntries = cacheResult.stats.removed;


            // 3. 커스텀 앵커 텍스트 임베딩 연산
            new Notice('Computing embeddings for classification anchors...');

            const anchorsWithVectors: {
                name: string;
                vector: number[];
            }[] = [];

            start = performance.now();

            for (const anchor of this.settings.anchors) {
                const output = await extractor(
                    `query: ${anchor.description}`,
                    {
                        pooling: 'mean',
                        normalize: true
                    }
                );

                anchorsWithVectors.push({
                    name: anchor.name,
                    vector: Array.from(output.data)
                });
            }

            timings.embedAnchors = performance.now() - start;
            stats.anchorCount = anchorsWithVectors.length;

            // 4. 의미 공간 상에서 유사도 비교하여 앵커별 할당
            // 결과를 담을 맵 초기화
            const columnBuckets: { [key: string]: BucketItem[] } = {};

            this.settings.anchors.forEach(anchor => {
                columnBuckets[anchor.name] = [];
            });

            start = performance.now();

            documents.forEach(doc => {
                let maxSim = -Infinity;
                let bestAnchorName = this.settings.anchors[0]?.name;

                anchorsWithVectors.forEach(anchor => {
                    const sim = cosineSimilarity(
                        doc.vector,
                        anchor.vector
                    );

                    if (sim > maxSim) {
                        maxSim = sim;
                        bestAnchorName = anchor.name;
                    }
                });

                if (
                    bestAnchorName &&
                    maxSim >= this.settings.similarityThreshold
                ) {
                    columnBuckets[bestAnchorName].push({
                        ...doc,
                        similarity: maxSim
                    });
                }
            });

            timings.classify = performance.now() - start;

            stats.classificationComparisons =
                documents.length * anchorsWithVectors.length;

            // 5. 캔버스 JSON 스키마 조립 (X축 가로 배열 레이아웃)
            start = performance.now();

            const canvasNodes: any[] = [];
            const canvasEdges: any[] = [];

            const cardWidth = 320;
            const cardHeight = 120;
            const columnSpacing = 100;
            const rowSpacing = 40;

            this.settings.anchors.forEach((anchor, colIdx) => {
                const colX = colIdx * (cardWidth + columnSpacing);

                canvasNodes.push({
                    id: `header-${colIdx}`,
                    type: 'text',
                    text: `## ${anchor.name}\n> ${anchor.description}`,
                    x: colX,
                    y: 0,
                    width: cardWidth,
                    height: 80
                });

                const docList = columnBuckets[anchor.name] || [];

                docList.forEach((doc, rowIdx) => {
                    const nodeY =
                        120 + rowIdx * (cardHeight + rowSpacing);

                    canvasNodes.push({
                        id: `doc-${colIdx}-${rowIdx}`,
                        type: 'file',
                        file: doc.path,
                        x: colX,
                        y: nodeY,
                        width: cardWidth,
                        height: cardHeight
                    });
                });
            });

            timings.layout = performance.now() - start;

            // 6. 노드(문서) 간의 엣지 연결선 그리기 (거미줄 방지 알고리즘)
            new Notice('Drawing semantic edges between documents...');

            let edgeCounter = 0;

            const allEdges: {
                fromIdx: number;
                toIdx: number;
                sim: number;
            }[] = [];

            const pairwiseStart = performance.now();

            for (let i = 0; i < documents.length; i++) {
                for (let j = i + 1; j < documents.length; j++) {
                    stats.pairComparisons++;

                    const sim = cosineSimilarity(
                        documents[i].vector,
                        documents[j].vector
                    );

                    if (sim >= this.settings.edgeSimilarityThreshold) {
                        allEdges.push({
                            fromIdx: i,
                            toIdx: j,
                            sim
                        });
                    }
                }
            }

            timings.pairwiseSimilarity =
                performance.now() - pairwiseStart;

            stats.edgeCandidates = allEdges.length;

            const edgeBuildStart = performance.now();

            allEdges.sort((a, b) => b.sim - a.sim);

            const nodeDegree = new Array(documents.length).fill(0);
            const MAX_DEGREE = this.settings.maxEdgeDegree;

            for (const edge of allEdges) {
                if (MAX_DEGREE > 0) {
                    if (
                        nodeDegree[edge.fromIdx] >= MAX_DEGREE ||
                        nodeDegree[edge.toIdx] >= MAX_DEGREE
                    ) {
                        continue;
                    }
                }

                const fromDoc = documents[edge.fromIdx];
                const toDoc = documents[edge.toIdx];

                const fromNodeId = this.findCanvasNodeId(
                    canvasNodes,
                    fromDoc.path
                );

                const toNodeId = this.findCanvasNodeId(
                    canvasNodes,
                    toDoc.path
                );

                if (fromNodeId && toNodeId) {
                    const isSameColumn =
                        fromNodeId.split('-')[1] ===
                        toNodeId.split('-')[1];

                    canvasEdges.push({
                        id: `edge-${edgeCounter++}`,
                        fromNode: fromNodeId,
                        fromSide: isSameColumn ? 'bottom' : 'right',
                        toNode: toNodeId,
                        toSide: isSameColumn ? 'top' : 'left',
                        label: `${Math.round(edge.sim * 100)}%`
                    });

                    nodeDegree[edge.fromIdx]++;
                    nodeDegree[edge.toIdx]++;
                }
            }

            timings.edgeBuild =
                performance.now() - edgeBuildStart;

            stats.canvasEdges = canvasEdges.length;

            // 7. 파일 쓰기 및 열기
            const canvasData = {
                nodes: canvasNodes,
                edges: canvasEdges
            };

            let outputFileName = this.settings.canvasFilename;

            if (!outputFileName.toLowerCase().endsWith('.canvas')) {
                outputFileName += '.canvas';
            }

            start = performance.now();
            const serializedCanvas =
                JSON.stringify(canvasData, null, 2);
            timings.serialize = performance.now() - start;

            start = performance.now();

            const existingFile =
                this.app.vault.getAbstractFileByPath(outputFileName);

            if (existingFile) {
                await this.app.vault.delete(existingFile);
            }

            await this.app.vault.create(
                outputFileName,
                serializedCanvas
            );

            timings.canvasWrite = performance.now() - start;

            // 8. 마크다운 인덱스 자동 생성 (Task 3)
            start = performance.now();

            let mdContent = `# Semantic Planner Index\n\n`;

            this.settings.anchors.forEach(anchor => {
                mdContent += `## ${anchor.name}\n`;

                const docs = columnBuckets[anchor.name] || [];
                const sortedDocs = [...docs].sort(
                    (a, b) => b.similarity - a.similarity
                );

                sortedDocs.forEach(doc => {
                    const simPercent =
                        Math.round(doc.similarity * 100);

                    mdContent +=
                        `- [[${doc.name.replace('.md', '')}]] ` +
                        `(Sim: ${simPercent}%)\n`;
                });

                mdContent += '\n';
            });

            timings.indexBuild = performance.now() - start;

            const mdFileName =
                outputFileName.replace('.canvas', '.md');

            start = performance.now();

            const existingMdFile =
                this.app.vault.getAbstractFileByPath(mdFileName);

            if (existingMdFile) {
                await this.app.vault.delete(existingMdFile);
            }

            await this.app.vault.create(mdFileName, mdContent);

            timings.indexWrite = performance.now() - start;

            // 사이드바 업데이트용 데이터 저장
            this.lastCanvasData = columnBuckets;

            // 사이드바가 열려있다면 즉시 렌더링 갱신
            const views = this.app.workspace.getLeavesOfType(SEMANTIC_NAVIGATOR_VIEW);
            if (views.length > 0) {
                (views[0].view as SemanticNavigatorView).renderList();
            }

            new Notice(`Success! Check '${outputFileName}' and '${mdFileName}'.`);

        } catch (err) {
            console.error(err);
            new Notice(
                'An error occurred while generating the canvas.'
            );
        } finally {
            timings.total = performance.now() - totalStart;

            const safeAverage = (
                total: number,
                count: number
            ): number => {
                return count === 0 ? 0 : total / count;
            };

            console.group('Semantic Canvas Benchmark');

            console.table({
                t_get_extractor: {
                    ms: timings.getExtractor.toFixed(2)
                },
                t_scan: {
                    ms: timings.scan.toFixed(2)
                },
                t_read: {
                    ms: timings.read.toFixed(2)
                },
                t_preprocess: {
                    ms: timings.preprocess.toFixed(2)
                },
                t_embed_documents: {
                    ms: timings.embedDocuments.toFixed(2)
                },
                t_embed_anchors: {
                    ms: timings.embedAnchors.toFixed(2)
                },
                t_classify: {
                    ms: timings.classify.toFixed(2)
                },
                t_layout: {
                    ms: timings.layout.toFixed(2)
                },
                t_pairwise_similarity: {
                    ms: timings.pairwiseSimilarity.toFixed(2)
                },
                t_edge_build: {
                    ms: timings.edgeBuild.toFixed(2)
                },
                t_serialize: {
                    ms: timings.serialize.toFixed(2)
                },
                t_canvas_write: {
                    ms: timings.canvasWrite.toFixed(2)
                },
                t_index_build: {
                    ms: timings.indexBuild.toFixed(2)
                },
                t_index_write: {
                    ms: timings.indexWrite.toFixed(2)
                },
                t_total: {
                    ms: timings.total.toFixed(2)
                }
            });

            console.table({
                scannedFiles: stats.scannedFiles,
                embeddedDocuments: stats.embeddedDocuments,
                skippedDocuments: stats.skippedDocuments,
                anchorCount: stats.anchorCount,
                classificationComparisons:
                    stats.classificationComparisons,
                pairComparisons: stats.pairComparisons,
                edgeCandidates: stats.edgeCandidates,
                canvasEdges: stats.canvasEdges,
                cacheFastHits: stats.cacheFastHits,
                cacheContentHits: stats.cacheContentHits,
                newDocumentEmbeddings: stats.newDocumentEmbeddings,
                repairedCacheEntries: stats.repairedCacheEntries,
                removedCacheEntries: stats.removedCacheEntries
            });

            console.table({
                averageReadPerScannedFileMs:
                    safeAverage(
                        timings.read,
                        stats.scannedFiles
                    ).toFixed(4),

                averagePreprocessPerScannedFileMs:
                    safeAverage(
                        timings.preprocess,
                        stats.scannedFiles
                    ).toFixed(4),

                averageEmbeddingPerDocumentMs:
                    safeAverage(
                        timings.embedDocuments,
                        stats.newDocumentEmbeddings
                    ).toFixed(4),

                averageClassificationComparisonMs:
                    safeAverage(
                        timings.classify,
                        stats.classificationComparisons
                    ).toFixed(6),

                averagePairComparisonMs:
                    safeAverage(
                        timings.pairwiseSimilarity,
                        stats.pairComparisons
                    ).toFixed(6)
            });

            console.groupEnd();
        }
    }

    findCanvasNodeId(nodes: any[], filePath: string): string | null {
        const found = nodes.find(n => n.type === 'file' && n.file === filePath);
        return found ? found.id : null;
    }
}

// 옵시디언 설정 탭 클래스 정의
class SemanticPlannerSettingTab extends PluginSettingTab {
    plugin: SemanticPlannerPlugin;

    constructor(app: App, plugin: SemanticPlannerPlugin) {
        super(app, plugin);
        this.plugin = plugin;
    }

    display(): void {
        const { containerEl } = this;
        containerEl.empty();

        containerEl.createEl('h2', { text: 'Semantic Planner Settings' });
        containerEl.createEl('p', { text: 'Configure custom classification columns (Anchors) based on semantic similarities of your notes.' });

        new Setting(containerEl)
            .setName('Similarity Threshold')
            .setDesc('Only documents with a semantic similarity above this threshold will be placed on the canvas. (Recommended: 0.80 - 0.85)')
            .addText(text => text
                .setValue(String(this.plugin.settings.similarityThreshold))
                .onChange(async (value) => {
                    const parsed = parseFloat(value);
                    if (!isNaN(parsed)) {
                        this.plugin.settings.similarityThreshold = parsed;
                        await this.plugin.saveSettings();
                    }
                }));

        new Setting(containerEl)
            .setName('Edge Similarity Threshold')
            .setDesc('The similarity threshold used for drawing semantic edges between documents. (Recommended: 0.87 - 0.90)')
            .addText(text => text
                .setValue(String(this.plugin.settings.edgeSimilarityThreshold))
                .onChange(async (value) => {
                    const parsed = parseFloat(value);
                    if (!isNaN(parsed)) {
                        this.plugin.settings.edgeSimilarityThreshold = parsed;
                        await this.plugin.saveSettings();
                    }
                }));

        new Setting(containerEl)
            .setName('Max Edge Degree')
            .setDesc('Maximum number of edges per document. Set to 0 to remove the limit and draw all valid edges. (Recommended: 2 - 4)')
            .addText(text => text
                .setValue(String(this.plugin.settings.maxEdgeDegree))
                .onChange(async (value) => {
                    const parsed = parseInt(value, 10);
                    if (!isNaN(parsed) && parsed >= 0) {
                        this.plugin.settings.maxEdgeDegree = parsed;
                        await this.plugin.saveSettings();
                    }
                }));

        new Setting(containerEl)
            .setName('Output Canvas Filename')
            .setDesc('The filename for the generated semantic canvas. If a file with the same name exists, it will be overwritten.')
            .addText(text => text
                .setValue(this.plugin.settings.canvasFilename)
                .onChange(async (value) => {
                    this.plugin.settings.canvasFilename = value;
                    await this.plugin.saveSettings();
                }));

        containerEl.createEl('h3', { text: 'Custom Anchor Settings' });

        this.plugin.settings.anchors.forEach((anchor, index) => {
            const s = new Setting(containerEl)
                .setName(`Anchor #${index + 1}: ${anchor.name}`)
                .addText(text => text
                    .setPlaceholder('Anchor Name (e.g., Career & Portfolio)')
                    .setValue(anchor.name)
                    .onChange(async (value) => {
                        anchor.name = value;
                        await this.plugin.saveSettings();
                    }))
                .addTextArea(text => text
                    .setPlaceholder('Semantic features and keywords describing this anchor...')
                    .setValue(anchor.description)
                    .onChange(async (value) => {
                        anchor.description = value;
                        await this.plugin.saveSettings();
                    }));

            s.addButton(btn => btn
                .setButtonText('Delete')
                .setWarning()
                .onClick(async () => {
                    this.plugin.settings.anchors.splice(index, 1);
                    await this.plugin.saveSettings();
                    this.display();
                }));
        });

        new Setting(containerEl)
            .addButton(btn => btn
                .setButtonText('Add New Anchor')
                .setCta()
                .onClick(async () => {
                    this.plugin.settings.anchors.push({ name: 'New Anchor', description: 'Enter a description and a list of keywords suitable for this classification.' });
                    await this.plugin.saveSettings();
                    this.display();
                }));
    }
}
