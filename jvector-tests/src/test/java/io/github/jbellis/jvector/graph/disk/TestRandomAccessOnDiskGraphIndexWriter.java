/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.jbellis.jvector.graph.disk;

import com.carrotsearch.randomizedtesting.annotations.ThreadLeakScope;
import io.github.jbellis.jvector.LuceneTestCase;
import io.github.jbellis.jvector.TestUtil;
import io.github.jbellis.jvector.disk.SimpleMappedReader;
import io.github.jbellis.jvector.graph.GraphIndexBuilder;
import io.github.jbellis.jvector.graph.ImmutableGraphIndex;
import io.github.jbellis.jvector.graph.ListRandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;
import org.junit.After;
import org.junit.Before;
import org.junit.Test;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static org.junit.Assert.assertEquals;

@ThreadLeakScope(ThreadLeakScope.Scope.NONE)
public class TestRandomAccessOnDiskGraphIndexWriter extends LuceneTestCase {
    private static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();

    private Path testDirectory;


    @Before
    public void setup() throws IOException {
        testDirectory = Files.createTempDirectory(this.getClass().getSimpleName());
    }

    @After
    public void tearDown() {
        TestUtil.deleteQuietly(testDirectory);
    }

    @Test
    public void testSingleLayerTwoPhase() throws IOException {
        testGraphWrite(false, true);
    }
    @Test
    public void testSingleLayerOnePhase() throws IOException {
        testGraphWrite(false, false);
    }
    @Test
    public void testMultiLayerTwoPhase() throws IOException {
        testGraphWrite(true, true);
    }
    @Test
    public void testMultiLayerOnePhase() throws IOException {
        testGraphWrite(true, false);
    }

    private void testGraphWrite(boolean addHierarchy, boolean twoPhase) throws IOException {
        int dimension = 16;
        int size = 100;
        int maxConnections = 8;
        int beamWidth = 100;
        float alpha = 1.2f;
        float neighborOverflow = 1.2f;

        // Create random vectors and build a graph
        var ravv = new ListRandomAccessVectorValues(
                new ArrayList<>(TestUtil.createRandomVectors(size, dimension)),
                dimension
        );

        var builder = new GraphIndexBuilder(
                ravv,
                VectorSimilarityFunction.COSINE,
                maxConnections,
                beamWidth,
                neighborOverflow,
                alpha,
                addHierarchy
        );
        ImmutableGraphIndex graph = TestUtil.buildSequentially(builder, ravv);

        // Path for two-phase write
        Path indexPath = testDirectory.resolve("graph_index");

        // Create feature state suppliers
        var suppliers = Feature.singleStateFactory(
                FeatureId.INLINE_VECTORS,
                nodeId -> new InlineVectors.State(ravv.getVector(nodeId))
        );

        // TWO-PHASE APPROACH: writeFeaturesInline then write
        try (var writer = new OnDiskParallelGraphIndexWriter.Builder(graph, indexPath)
                .withParallelDirectBuffers(true)
                .with(new InlineVectors(ravv.dimension()))
                .build()) {
            if (twoPhase) {
                // Phase 1: Write inline features for all nodes
                for (int ordinal = 0; ordinal < graph.size(0); ordinal++) {
                    Map<FeatureId, Feature.State> stateMap = Map.of(
                            FeatureId.INLINE_VECTORS,
                            new InlineVectors.State(ravv.getVector(ordinal))
                    );
                    writer.writeFeaturesInline(ordinal, stateMap);
                }
                // Phase 2: Write the complete graph (including edges and metadata)
                writer.write(Map.of());
            } else {
                // Write everything in one call
                writer.write(suppliers);
            }
        }
        // Verify both graphs load correctly and are equivalent
        try (var readerSupplier = new SimpleMappedReader.Supplier(indexPath)) {
             var onDiskGraph = OnDiskGraphIndex.load(readerSupplier);
             TestUtil.assertGraphEquals(graph, onDiskGraph);
             TestOnDiskGraphIndex.validateVectors(onDiskGraph.getView(), ravv);
        }
    }

    @Test
    public void testOrdinalHolesOnePhase() throws IOException {
        testGraphWriteWithHoles(false);
    }

    @Test
    public void testOrdinalHolesTwoPhase() throws IOException {
        testGraphWriteWithHoles(true);
    }

    /**
     * Exercises the OMITTED-ordinal ("hole") branch of NodeRecordTask for both the batched
     * (one-phase) and legacy (two-phase / writeFeaturesInline) parallel write paths, using an
     * OrdinalMapper that leaves gaps in the new ordinal space.
     */
    private void testGraphWriteWithHoles(boolean twoPhase) throws IOException {
        int dimension = 8;
        int size = 6;
        int maxConnections = 4;
        int beamWidth = 20;
        float alpha = 1.2f;
        float neighborOverflow = 1.2f;

        var ravv = new ListRandomAccessVectorValues(
                new ArrayList<>(TestUtil.createRandomVectors(size, dimension)),
                dimension
        );

        var builder = new GraphIndexBuilder(
                ravv,
                VectorSimilarityFunction.COSINE,
                maxConnections,
                beamWidth,
                neighborOverflow,
                alpha,
                false
        );
        ImmutableGraphIndex graph = TestUtil.buildSequentially(builder, ravv);

        // Map old ordinals 0..size-1 onto a sparser new ordinal space, leaving holes at new
        // ordinals 3, 6 and 7 (maxOrdinal is 8, so the disk-resident ordinal space is 0..8).
        int[] newOrdinals = {0, 1, 2, 4, 5, 8};
        Map<Integer, Integer> oldToNew = new HashMap<>();
        for (int i = 0; i < size; i++) {
            oldToNew.put(i, newOrdinals[i]);
        }
        var mapper = new OrdinalMapper.MapMapper(oldToNew);
        int maxOrdinal = mapper.maxOrdinal();
        Set<Integer> holeOrdinals = new HashSet<>(List.of(3, 6, 7));

        Path indexPath = testDirectory.resolve("graph_index_holes");

        var suppliers = Feature.singleStateFactory(
                FeatureId.INLINE_VECTORS,
                nodeId -> new InlineVectors.State(ravv.getVector(nodeId))
        );

        try (var writer = new OnDiskParallelGraphIndexWriter.Builder(graph, indexPath)
                .withParallelDirectBuffers(true)
                .with(new InlineVectors(ravv.dimension()))
                .withMapper(mapper)
                .build()) {
            if (twoPhase) {
                for (int oldOrdinal = 0; oldOrdinal < graph.size(0); oldOrdinal++) {
                    Map<FeatureId, Feature.State> stateMap = Map.of(
                            FeatureId.INLINE_VECTORS,
                            new InlineVectors.State(ravv.getVector(oldOrdinal))
                    );
                    writer.writeFeaturesInline(mapper.oldToNew(oldOrdinal), stateMap);
                }
                writer.write(Map.of());
            } else {
                writer.write(suppliers);
            }
        }

        try (var readerSupplier = new SimpleMappedReader.Supplier(indexPath)) {
            var onDiskGraph = OnDiskGraphIndex.load(readerSupplier);
            // The on-disk L0 record range is [0, maxOrdinal], regardless of the header's
            // declared layer-0 size (which reflects the source graph's node count).
            var view = onDiskGraph.getView();

            for (int oldOrdinal = 0; oldOrdinal < size; oldOrdinal++) {
                int newOrdinal = mapper.oldToNew(oldOrdinal);
                assertEquals("vector mismatch at new ordinal " + newOrdinal,
                        ravv.getVector(oldOrdinal), view.getVector(newOrdinal));
            }

            var zero = vectorTypeSupport.createFloatVector(dimension);
            for (int newOrdinal = 0; newOrdinal <= maxOrdinal; newOrdinal++) {
                if (holeOrdinals.contains(newOrdinal)) {
                    assertEquals("hole at new ordinal " + newOrdinal + " should have no neighbors",
                            0, view.getNeighborsIterator(0, newOrdinal).size());
                    assertEquals("hole at new ordinal " + newOrdinal + " should have a zero vector",
                            zero, view.getVector(newOrdinal));
                }
            }
            view.close();
        }
    }

}
