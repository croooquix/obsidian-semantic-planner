import { describe, expect, it, vi } from 'vitest';
import {
    createEmptyEmbeddingCache,
    persistCacheSafely,
    processDocumentsWithCache,
    type DocumentSource,
    type Embedder,
    type EmbeddingConfig,
} from '../embedding-cache';

const BASE_CONFIG: EmbeddingConfig = {
    modelId: 'Xenova/multilingual-e5-small',
    preprocessingVersion: 1,
    dimensions: 3,
    inputPrefix: 'passage: ',
    pooling: 'mean',
    normalize: true,
};

const document = (
    path: string,
    content: string,
    mtime = 1,
): DocumentSource => ({
    path,
    content,
    mtime,
    size: new TextEncoder().encode(content).byteLength,
});

const createFakeEmbedder = (): Embedder & {
    embed: ReturnType<typeof vi.fn>;
} => ({
    embed: vi.fn(async (input: string) => {
        const seed = [...input].reduce(
            (sum, character) => sum + character.charCodeAt(0),
            0,
        );
        const raw = new Float32Array([
            (seed % 7) + 1,
            (seed % 11) + 1,
            (seed % 13) + 1,
        ]);
        const norm = Math.sqrt(raw.reduce(
            (sum, value) => sum + value * value,
            0,
        ));
        return Float32Array.from(raw, value => value / norm);
    }),
});

describe('document embedding cache policy', () => {
    it('embeds every document when the cache is empty', async () => {
        const embedder = createFakeEmbedder();
        const documents = [
            document('A.md', 'alpha'),
            document('B.md', 'beta'),
        ];

        const result = await processDocumentsWithCache({
            documents,
            cache: createEmptyEmbeddingCache(),
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder,
        });

        expect(embedder.embed).toHaveBeenCalledTimes(2);
        expect(result.stats.embedded).toBe(2);
        expect(Object.keys(result.cache.entries)).toHaveLength(2);
    });

    it('reuses a cached vector when processed content is unchanged', async () => {
        const firstEmbedder = createFakeEmbedder();
        const first = await processDocumentsWithCache({
            documents: [document('A.md', 'same content', 1)],
            cache: createEmptyEmbeddingCache(),
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder: firstEmbedder,
        });
        const secondEmbedder = createFakeEmbedder();

        const second = await processDocumentsWithCache({
            // mtime changes, forcing the content-hash fallback path.
            documents: [document('A.md', 'same content', 2)],
            cache: first.cache,
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder: secondEmbedder,
        });

        expect(secondEmbedder.embed).not.toHaveBeenCalled();
        expect(second.stats.contentHits).toBe(1);
        expect(second.documents[0].vector).toEqual(first.documents[0].vector);
    });

    it('re-embeds only the document whose content changed', async () => {
        const first = await processDocumentsWithCache({
            documents: [
                document('A.md', 'alpha', 1),
                document('B.md', 'beta', 1),
            ],
            cache: createEmptyEmbeddingCache(),
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder: createFakeEmbedder(),
        });
        const embedder = createFakeEmbedder();

        const second = await processDocumentsWithCache({
            documents: [
                document('A.md', 'alpha changed', 2),
                document('B.md', 'beta', 1),
            ],
            cache: first.cache,
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder,
        });

        expect(embedder.embed).toHaveBeenCalledTimes(1);
        expect(embedder.embed).toHaveBeenCalledWith('passage: alpha changed');
        expect(second.stats.fastHits).toBe(1);
        expect(second.stats.embedded).toBe(1);
    });

    it('does not reuse vectors when the model ID changes', async () => {
        const documents = [
            document('A.md', 'alpha'),
            document('B.md', 'beta'),
        ];
        const first = await processDocumentsWithCache({
            documents,
            cache: createEmptyEmbeddingCache(),
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder: createFakeEmbedder(),
        });
        const embedder = createFakeEmbedder();

        await processDocumentsWithCache({
            documents,
            cache: first.cache,
            config: { ...BASE_CONFIG, modelId: 'another-model' },
            preprocess: value => value,
            embedder,
        });

        expect(embedder.embed).toHaveBeenCalledTimes(2);
    });

    it('does not reuse vectors when the preprocessing version changes', async () => {
        const documents = [
            document('A.md', 'alpha'),
            document('B.md', 'beta'),
        ];
        const first = await processDocumentsWithCache({
            documents,
            cache: createEmptyEmbeddingCache(),
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder: createFakeEmbedder(),
        });
        const embedder = createFakeEmbedder();

        await processDocumentsWithCache({
            documents,
            cache: first.cache,
            config: { ...BASE_CONFIG, preprocessingVersion: 2 },
            preprocess: value => value,
            embedder,
        });

        expect(embedder.embed).toHaveBeenCalledTimes(2);
    });

    it('removes cache entries for deleted documents', async () => {
        const first = await processDocumentsWithCache({
            documents: [
                document('A.md', 'alpha'),
                document('B.md', 'beta'),
            ],
            cache: createEmptyEmbeddingCache(),
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder: createFakeEmbedder(),
        });

        const second = await processDocumentsWithCache({
            documents: [document('A.md', 'alpha')],
            cache: first.cache,
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder: createFakeEmbedder(),
        });

        expect(Object.keys(second.cache.entries)).toEqual(['A.md']);
        expect(second.stats.removed).toBe(1);
    });

    it('recovers from corrupted cache data without stopping the run', async () => {
        const first = await processDocumentsWithCache({
            documents: [document('A.md', 'alpha')],
            cache: createEmptyEmbeddingCache(),
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder: createFakeEmbedder(),
        });
        first.cache.entries['A.md'].vectorBase64 = 'not-valid-base64!';
        const embedder = createFakeEmbedder();

        const recovered = await processDocumentsWithCache({
            documents: [document('A.md', 'alpha')],
            cache: first.cache,
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder,
        });

        expect(embedder.embed).toHaveBeenCalledTimes(1);
        expect(recovered.stats.repaired).toBe(1);
        expect(recovered.documents).toHaveLength(1);

        const resetEmbedder = createFakeEmbedder();
        const reset = await processDocumentsWithCache({
            documents: [document('A.md', 'alpha')],
            cache: { schemaVersion: 1, entries: null },
            config: BASE_CONFIG,
            preprocess: value => value,
            embedder: resetEmbedder,
        });

        expect(resetEmbedder.embed).toHaveBeenCalledTimes(1);
        expect(reset.stats.cacheReset).toBe(true);
        expect(reset.documents).toHaveLength(1);
    });

    it('does not throw when cache persistence fails', async () => {
        const save = vi.fn(async () => {
            throw new Error('disk full');
        });

        const saved = await persistCacheSafely(
            createEmptyEmbeddingCache(),
            save,
        );

        expect(saved).toBe(false);
        expect(save).toHaveBeenCalledTimes(1);
    });
});
