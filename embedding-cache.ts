export const EMBEDDING_CACHE_SCHEMA_VERSION = 1;

export interface EmbeddingConfig {
    modelId: string;
    modelRevision?: string;
    engineVersion?: string;
    preprocessingVersion: number;
    dimensions: number;
    inputPrefix: string;
    pooling: 'mean';
    normalize: boolean;
}

export interface DocumentSource {
    path: string;
    content: string;
    mtime: number;
    size: number;
}

export interface Embedder {
    embed(input: string): Promise<Float32Array>;
}

export interface CachedEmbedding {
    path: string;
    sourceMtime: number;
    sourceSize: number;
    contentHash: string;
    embeddingSignature: string;
    vectorBase64: string;
}

export interface EmbeddingCacheState {
    schemaVersion: number;
    entries: Record<string, CachedEmbedding>;
}

export interface CachedDocumentVector {
    path: string;
    vector: Float32Array;
}

export interface CacheProcessingStats {
    fastHits: number;
    contentHits: number;
    embedded: number;
    removed: number;
    repaired: number;
    cacheReset: boolean;
}

export interface ProcessDocumentsOptions {
    documents: readonly DocumentSource[];
    cache: unknown;
    config: EmbeddingConfig;
    preprocess(content: string): string;
    embedder: Embedder;
    dirtyPaths?: ReadonlySet<string>;
}

export interface ProcessDocumentsResult {
    documents: CachedDocumentVector[];
    cache: EmbeddingCacheState;
    stats: CacheProcessingStats;
}

export const createEmptyEmbeddingCache = (): EmbeddingCacheState => ({
    schemaVersion: EMBEDDING_CACHE_SCHEMA_VERSION,
    entries: {},
});

export const persistCacheSafely = async (
    cache: EmbeddingCacheState,
    save: (cache: EmbeddingCacheState) => Promise<void>,
): Promise<boolean> => {
    try {
        await save(cache);
        return true;
    } catch {
        return false;
    }
};

export const createEmbeddingSignature = (
    config: EmbeddingConfig,
): string => JSON.stringify({
    modelId: config.modelId,
    modelRevision: config.modelRevision ?? null,
    engineVersion: config.engineVersion ?? null,
    preprocessingVersion: config.preprocessingVersion,
    dimensions: config.dimensions,
    inputPrefix: config.inputPrefix,
    pooling: config.pooling,
    normalize: config.normalize,
});

const isRecord = (value: unknown): value is Record<string, unknown> => (
    typeof value === 'object' && value !== null && !Array.isArray(value)
);

const normalizeCache = (
    value: unknown,
): { cache: EmbeddingCacheState; reset: boolean } => {
    if (!isRecord(value)) {
        return { cache: createEmptyEmbeddingCache(), reset: true };
    }

    if (
        value.schemaVersion !== EMBEDDING_CACHE_SCHEMA_VERSION ||
        !isRecord(value.entries)
    ) {
        return { cache: createEmptyEmbeddingCache(), reset: true };
    }

    return {
        cache: {
            schemaVersion: EMBEDDING_CACHE_SCHEMA_VERSION,
            entries: value.entries as Record<string, CachedEmbedding>,
        },
        reset: false,
    };
};

const isCachedEmbedding = (value: unknown): value is CachedEmbedding => {
    if (!isRecord(value)) {
        return false;
    }

    return (
        typeof value.path === 'string' &&
        typeof value.sourceMtime === 'number' &&
        typeof value.sourceSize === 'number' &&
        typeof value.contentHash === 'string' &&
        typeof value.embeddingSignature === 'string' &&
        typeof value.vectorBase64 === 'string'
    );
};

const bytesToBase64 = (bytes: Uint8Array): string => {
    let binary = '';
    const chunkSize = 0x8000;

    for (let offset = 0; offset < bytes.length; offset += chunkSize) {
        const chunk = bytes.subarray(offset, offset + chunkSize);
        binary += String.fromCharCode(...chunk);
    }

    return btoa(binary);
};

const base64ToBytes = (encoded: string): Uint8Array | null => {
    if (
        encoded.length === 0 ||
        encoded.length % 4 !== 0 ||
        !/^[A-Za-z0-9+/]*={0,2}$/.test(encoded)
    ) {
        return null;
    }

    try {
        const binary = atob(encoded);
        const bytes = new Uint8Array(binary.length);

        for (let index = 0; index < binary.length; index++) {
            bytes[index] = binary.charCodeAt(index);
        }

        return bytes;
    } catch {
        return null;
    }
};

export const encodeVector = (vector: Float32Array): string => {
    const bytes = new Uint8Array(
        vector.length * Float32Array.BYTES_PER_ELEMENT,
    );
    const view = new DataView(bytes.buffer);

    vector.forEach((value, index) => {
        view.setFloat32(
            index * Float32Array.BYTES_PER_ELEMENT,
            value,
            true,
        );
    });

    return bytesToBase64(bytes);
};

export const decodeAndValidateVector = (
    encoded: string,
    config: EmbeddingConfig,
): Float32Array | null => {
    const bytes = base64ToBytes(encoded);
    const expectedByteLength = (
        config.dimensions * Float32Array.BYTES_PER_ELEMENT
    );

    if (!bytes || bytes.byteLength !== expectedByteLength) {
        return null;
    }

    const view = new DataView(
        bytes.buffer,
        bytes.byteOffset,
        bytes.byteLength,
    );
    const vector = new Float32Array(config.dimensions);
    let squaredNorm = 0;

    for (let index = 0; index < config.dimensions; index++) {
        const value = view.getFloat32(
            index * Float32Array.BYTES_PER_ELEMENT,
            true,
        );

        if (!Number.isFinite(value)) {
            return null;
        }

        vector[index] = value;
        squaredNorm += value * value;
    }

    if (config.normalize) {
        const norm = Math.sqrt(squaredNorm);
        if (Math.abs(norm - 1) > 0.02) {
            return null;
        }
    }

    return vector;
};

export const hashEmbeddingInput = async (input: string): Promise<string> => {
    const digest = await crypto.subtle.digest(
        'SHA-256',
        new TextEncoder().encode(input),
    );

    return Array.from(new Uint8Array(digest))
        .map(byte => byte.toString(16).padStart(2, '0'))
        .join('');
};

const validateFreshVector = (
    vector: Float32Array,
    config: EmbeddingConfig,
): void => {
    const encoded = encodeVector(vector);
    if (!decodeAndValidateVector(encoded, config)) {
        throw new Error('Embedder returned an invalid vector.');
    }
};

export const processDocumentsWithCache = async ({
    documents,
    cache: rawCache,
    config,
    preprocess,
    embedder,
    dirtyPaths = new Set<string>(),
}: ProcessDocumentsOptions): Promise<ProcessDocumentsResult> => {
    const normalized = normalizeCache(rawCache);
    const sourceEntries = normalized.cache.entries;
    const signature = createEmbeddingSignature(config);
    const currentPaths = new Set(documents.map(document => document.path));
    const nextCache = createEmptyEmbeddingCache();
    const resultDocuments: CachedDocumentVector[] = [];
    const repairedPaths = new Set<string>();
    const stats: CacheProcessingStats = {
        fastHits: 0,
        contentHits: 0,
        embedded: 0,
        removed: Object.keys(sourceEntries).filter(
            path => !currentPaths.has(path),
        ).length,
        repaired: 0,
        cacheReset: normalized.reset,
    };

    const contentCandidates = new Map<string, CachedEmbedding[]>();
    Object.values(sourceEntries).forEach(entry => {
        if (!isCachedEmbedding(entry)) {
            return;
        }

        const key = `${entry.embeddingSignature}:${entry.contentHash}`;
        const candidates = contentCandidates.get(key) ?? [];
        candidates.push(entry);
        contentCandidates.set(key, candidates);
    });

    const markRepaired = (path: string): void => {
        if (!repairedPaths.has(path)) {
            repairedPaths.add(path);
            stats.repaired++;
        }
    };

    for (const document of documents) {
        const cached = sourceEntries[document.path];
        const cachedIsStructured = isCachedEmbedding(cached);
        const canUseFastPath = (
            cachedIsStructured &&
            !dirtyPaths.has(document.path) &&
            cached.sourceMtime === document.mtime &&
            cached.sourceSize === document.size &&
            cached.embeddingSignature === signature
        );

        if (canUseFastPath) {
            const vector = decodeAndValidateVector(
                cached.vectorBase64,
                config,
            );

            if (vector) {
                nextCache.entries[document.path] = { ...cached };
                resultDocuments.push({ path: document.path, vector });
                stats.fastHits++;
                continue;
            }

            markRepaired(document.path);
        } else if (cached !== undefined && !cachedIsStructured) {
            markRepaired(document.path);
        }

        const embeddingInput = config.inputPrefix + preprocess(document.content);
        const contentHash = await hashEmbeddingInput(embeddingInput);
        const candidateKey = `${signature}:${contentHash}`;
        const candidates = contentCandidates.get(candidateKey) ?? [];
        let reusedVector: Float32Array | null = null;
        let reusedBase64 = '';

        for (const candidate of candidates) {
            const vector = decodeAndValidateVector(
                candidate.vectorBase64,
                config,
            );

            if (vector) {
                reusedVector = vector;
                reusedBase64 = candidate.vectorBase64;
                break;
            }

            markRepaired(document.path);
        }

        if (reusedVector) {
            nextCache.entries[document.path] = {
                path: document.path,
                sourceMtime: document.mtime,
                sourceSize: document.size,
                contentHash,
                embeddingSignature: signature,
                vectorBase64: reusedBase64,
            };
            resultDocuments.push({
                path: document.path,
                vector: reusedVector,
            });
            stats.contentHits++;
            continue;
        }

        const vector = await embedder.embed(embeddingInput);
        validateFreshVector(vector, config);
        nextCache.entries[document.path] = {
            path: document.path,
            sourceMtime: document.mtime,
            sourceSize: document.size,
            contentHash,
            embeddingSignature: signature,
            vectorBase64: encodeVector(vector),
        };
        resultDocuments.push({ path: document.path, vector });
        stats.embedded++;
    }

    return {
        documents: resultDocuments,
        cache: nextCache,
        stats,
    };
};
