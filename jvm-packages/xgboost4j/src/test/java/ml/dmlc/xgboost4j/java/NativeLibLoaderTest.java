/*
 Copyright (c) 2026 by Contributors

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

 http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.
 */
package ml.dmlc.xgboost4j.java;

import java.io.File;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;

import org.junit.After;
import org.junit.Before;
import org.junit.Rule;
import org.junit.Test;
import org.junit.rules.TemporaryFolder;

import static org.junit.Assert.assertArrayEquals;
import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertThrows;

public class NativeLibLoaderTest {
  private static final String TMPDIR = "xgboostruntime.tmpdir";
  private static final String RESOURCE = "/native-loader-fixture.txt";

  @Rule
  public final TemporaryFolder folder = new TemporaryFolder();
  private String previousDirectory;

  @Before
  public void clearDirectory() {
    previousDirectory = System.clearProperty(TMPDIR);
  }

  @After
  public void restoreDirectory() {
    if (previousDirectory == null) {
      System.clearProperty(TMPDIR);
    } else {
      System.setProperty(TMPDIR, previousDirectory);
    }
  }

  @Test
  public void extractsResourceIntoConfiguredDirectory() throws IOException {
    File directory = folder.newFolder();
    System.setProperty(TMPDIR, directory.getPath());
    File extracted = new File(NativeLibLoader.createTempFileFromResource(RESOURCE));

    assertEquals(directory.getCanonicalFile(), extracted.getCanonicalFile().getParentFile());
    assertArrayEquals("XGBoost4J test resource\n".getBytes(StandardCharsets.UTF_8),
        Files.readAllBytes(extracted.toPath()));
  }

  @Test
  public void usesJvmTempDirectoryByDefault() throws IOException {
    File extracted = new File(NativeLibLoader.createTempFileFromResource(RESOURCE));
    try {
      assertEquals(new File(System.getProperty("java.io.tmpdir")).getCanonicalFile(),
          extracted.getCanonicalFile().getParentFile());
    } finally {
      Files.delete(extracted.toPath());
    }
  }

  @Test
  public void rejectsFileAsExtractionDirectory() throws IOException {
    System.setProperty(TMPDIR, folder.newFile().getPath());
    assertThrows(IOException.class, () -> NativeLibLoader.createTempFileFromResource(RESOURCE));
  }
}
