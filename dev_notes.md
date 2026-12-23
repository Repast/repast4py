# Development Notes #

### Compiling and Testing ###
Compile with: 

`CC=mpicxx CXX=mpicxx python setup.py build_ext --inplace`

or for debugging:

`CC=mpicxx CXX=mpicxx CFLAGS="-O0 -g" CXXFLAGS="-O0 -g" python setup.py build_ext --inplace`


There are 3 types of python unit tests:

1. Ordinary single process tests. Run with:

`python -m unittest discover tests` 

2. Multiprocess (9 procs) mpi tests for 2D spaces. Run with:

```
mpirun -n 9 python -m unittest tests.shared_obj_tests
mpirun -n 9 python -m unittest tests.shared_vl_tests
mpirun -n 9 python -m unittest tests.ctopo_tests
```

3. Multiprocess (18 procs) mpi tests for 3D spaces. Run with:

```
mpirun -n 18 python -m unittest tests.shared_obj_tests.SharedGridTests.test_buffer_data_3d
mpirun -n 18 python -m unittest tests.shared_obj_tests.SharedGridTests.test_buffer_data_3d_periodic
```

4. Multiprocess (4 procs) mpi tests for logging and network support. Run with:

```
mpirun -n 4 python -m unittest tests.logging_tests
mpirun -n 4 python -m unittest tests.shared_network_tests
```


There are also some C++ unitests. C++ tests can be compiled with the Makefile in the tests directory. 
Copy the Makefile to a `Release` or `Debug` directory at the top level, and edit it as necessary.
The  makefile target 'tests' will compile a `unit_tests` executable. Run the tests with:

```
mpirun -n 9 ./unit_tests --gtest_filter=CartesianTopology.*
./unit_tests --gtest_filter=SpatialTreeTests.*
```

### Testing both build modes with tox ###

`tox` builds and runs the test suite for both build modes across Python versions.
The environments are generative: `py{310,311,312,313,314,315}-{mpi,mock}`.

* `*-mpi` envs build the default native-MPI variant (`CC=CXX=mpicxx`) and run the
  single-process tests plus the `mpirun` parallel suites.
* `*-mock` envs build the single-rank variant (`R4PY_NO_MPI=1`, no native MPI
  and no mpi4py) and run the single-process tests.

Common invocations:

```
tox                 # all environments (both modes, all Python versions)
tox -f mpi          # default native-MPI mode, all Python versions
tox -f mock         # single-rank mock mode, all Python versions
tox -e py312-mpi    # a single environment
tox -e py312-mock
```

tox builds the package itself per environment and sets `CC`/`CXX` to `mpicxx` for
the `mpi` envs (taken from `PATH`), so those do not need to be set on the command
line. The `mpi` envs require an MPI installation (`mpicxx`, `mpirun`); the `mock`
envs require neither.

These builds are non-editable and stay out of the source tree, so running tox does
not disturb an in-tree `build_ext --inplace` build. Switching an in-tree build
between the two modes also needs no cleaning: each mode has its own build directory
(`build/` and `build/nompi/`), so a rebuild cannot relink the other mode's objects.

## Requirements

Runtime dependencies are declared in `get_install_requires()` in `setup.py`
(`requirements.txt` is the same list plus `coverage`, for development). The supported
Python versions are set by `python_requires` and the classifiers in `setup.cfg`.

* Python 3.10 - 3.15 (`python_requires = >= 3.10, < 3.16`; 3.15 is in the tox envlist
  but not yet in the classifiers or CI)
* NumPy
* numba
* PyTorch (`torch`)
* networkx >= 2.6.2
* pyyaml
* Cython
* dill
* mpi4py (default native-MPI build only; the single-rank build, `R4PY_NO_MPI=1`,
  uses the bundled pure-Python stub and does not need it)

Building the default variant also needs an MPI installation with `mpicxx`. The
single-rank variant needs only a C++ compiler. Both need numpy at build time
(`pyproject.toml`); mpi4py is added as a build requirement for the native-MPI build
by the in-tree backend `build_support/r4py_backend.py`.

Development tools: tox, flake8, coverage, and (for the tests) gtest for the C++ tests.

## Linting ##

flake8 - configuration, exclusions etc. are in setup.cfg

## Documentation Guidelines ##

* Use Sphinx and readthedocs.io

https://docs.python-guide.org/writing/documentation/#sphinx

* Use restructured text:

https://www.sphinx-doc.org/en/master/usage/restructuredtext/basics.html

* Use google style doc strings:

https://www.sphinx-doc.org/en/1.8/usage/extensions/example_google.html?highlight=docstring

* Pep 484 type hints - when these are present then they do not need to be included in the doc string

## Generating API Docs ##

If a new module is added then, from within the docs directory `sphinx-apidoc -e -o source ../src/repast4py` 
to generate the rst for that module.

And `make html` to create the html docs.

`make clean` followed by `make html` will build from scratch.


## Generating ASCIIDoc Manual ##

### Prerequisites ###

1. Install asciidoctor.
  * With apt (Ubuntu): `sudo apt-get install -y asciidoctor`
  * Other OSes, see `https://docs.asciidoctor.org/asciidoctor/latest/install/`
2. Install pygments for code syntax highlighting.
  * Ubuntu: `gem install --user-install pygments.rb`
  * Other OSes, see `https://docs.asciidoctor.org/asciidoctor/latest/syntax-highlighting/pygments/`

Currently (08/09/2021) the docs are generated as single html page. If we want multiple
pages, see `https://github.com/owenh000/asciidoctor-multipage`

### Generating the Docs ###

```
cd docs/guide
asciidoctor user_guide.adoc
```

This generates a user_guide.html that can be viewed in a browser.

### Creating a Distribution ###

`CC=mpicxx CXX=mpicxx python -m build`

creates a source tar.gz and a wheel in `dist/`

https://packaging.python.org/guides/distributing-packages-using-setuptools/#packaging-your-project
https://setuptools.readthedocs.io/en/latest/userguide/index.html
https://packaging.python.org/tutorials/packaging-projects/#packaging-python-projects

Note that a whl created on linux cannot be uploaded. See the many linux project:
https://github.com/pypa/manylinux

Testing the source dist in a virtual env with tox — see "Testing both build modes
with tox" above for the environment names. The `-r` flag recreates the virtual
envs if needed:

`tox -r -f mpi`

If using conda for Python, switch to the appropriate
environment, and then use tox's -e argument to select
the env that matches the activated conda environment:

```
tox -e py312-mpi
tox -e py312-mock
```

### Uploading to PyPI (or testpypi)

This uses ~/.pypirc for API token authentication

python3 -m twine upload --repository repast4py dist/*.tar.gz

### Testing from testPyPI

CC=mpicxx pip3 install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple repast4py

### Tagging a Release ###

The version number lives in `src/repast4py/__init__.py` (`__version__`). Tags are
the version prefixed with `v` (e.g. `v1.3.2`). Releases are cut from `master`, so
merge `develop` into `master` first, and make sure the version has been bumped.

```
git checkout master
git pull
git tag -a v1.3.2 -m "repast4py 1.3.2"
git push origin v1.3.2
```

Check existing tags with `git tag`. To undo a tag that has not been released:
`git tag -d v1.3.2` and `git push origin --delete v1.3.2`.

### Adding the Stand-alone (Mock) Windows Wheels to a GitHub Release ###

The `ci-build` workflow ([.github/workflows/wheels.yml](.github/workflows/wheels.yml))
builds the single-rank ("mock") wheels, which need no MPI, on Linux, macOS and Windows
and uploads each platform's wheels as an artifact named `cibw-wheels-mock-<os>`
(e.g. `cibw-wheels-mock-windows-latest`). The workflow runs on pushes to `master`
and `develop`, and when a release is published. These wheels are attached to the
GitHub release by hand, as below. Requires the [GitHub CLI](https://cli.github.com/)
(`gh auth login`).

1. Find the successful `ci-build` run for the commit that was tagged (the push to
   `master`, or the run triggered by publishing the release):

   ```
   gh run list --workflow ci-build --branch master --limit 5
   ```

2. Download the Windows mock wheel artifact using that run's id:

   ```
   gh run download <run-id> -n cibw-wheels-mock-windows-latest -D mock_wheels_win
   ls mock_wheels_win
   ```

   This should contain a `.whl` for each Python version and architecture (cp310-cp314,
   `win_amd64` and `win32`). The artifact can also be downloaded from the run's page
   on github.com (Actions tab, Artifacts section at the bottom). Artifacts expire
   (90 days by default).

3. Create the release for the tag, if it does not already exist, and upload the
   wheels. Note that publishing the release triggers the workflow again.

   ```
   gh release create v1.3.2 --title "repast4py 1.3.2" --notes "Release notes here"
   gh release upload v1.3.2 mock_wheels_win/*.whl
   ```

   If the release already exists (e.g. it was created through the github.com UI),
   skip `gh release create` and just run `gh release upload`. Add `--clobber` to
   replace an asset that was already uploaded.

Check that the wheel filenames contain the right version number. Release asset names
must be unique, so do not upload the native-MPI wheels (which have identical filenames
to the mock wheels) to the same release.

### Updating the Windows Install Docs ###

Once the wheels are attached to the release, update `docs/web/windows_install.adoc`
so that it points at them. In the "Download the wheel that matches your Python version"
list, change the version number to the new release in both the URL and the link text
of each entry, e.g.

```
* 3.12: https://github.com/Repast/repast4py/releases/download/v1.3.2/repast4py-1.3.2-cp312-cp312-win_amd64.whl[repast4py-1.3.2-cp312-cp312-win_amd64.whl]
```

Add or remove entries if the set of supported Python versions has changed. Check that
each link works (the file name must exactly match an asset on the release page).

Then regenerate the web docs. `docs/web/build.sh` writes the html into a checkout of
the website repo (`repast4py.site`), which it expects at
`$HOME/Documents/repos/repast4py.site` (see `REPO` in the script). From `docs/web`:

```
./build.sh -l
```

`-l` builds the landing page, the macOS MPI install doc, and `windows_install.html`
(requires asciidoctor, see "Generating ASCIIDoc Manual"). Then commit and push the
updated html in the `repast4py.site` repo to publish it. The html is not kept in this
repo, but the updated `windows_install.adoc` should be committed here.

## Multi Process Seg Fault Debugging

See https://www.open-mpi.org/faq/?category=debugging#serial-debuggers for using gdb with mpi.

General idea is to add this code

```
  {
         volatile int i = 0;
         char hostname[256];
         gethostname(hostname, sizeof(hostname));
         printf("PID %d on %s ready for attach\n", getpid(), hostname);
         fflush(stdout);
         while (0 == i)
             sleep(5);
    }
```

to the module code function call that's triggering the segfault, and follow the directions in the link above. Note that might have to run gdb via sudo.