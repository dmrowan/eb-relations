from setuptools import setup, find_packages

setup(name = "ebrelations",
    version = 0.1,
    description = "Empirical relations for stellar radii and masses from detached eclipsing binaries",
    author = "Dom Rowan",
    author_email = "",
    packages = find_packages(include=['ebrelations', 'ebrelations.*']),
    package_data = {'ebrelations':['data/*']},
    include_package_data = True,
    classifiers=[
      'Intended Audience :: Science/Research',
      'Operating System :: OS Independent',
      'Programming Language :: Python :: 3',
      'License :: OSI Approved :: MIT License',
      'Topic :: Scientific/Engineering :: Astronomy'
      ],
    zip_safe=False,
    python_requires=">=3.7",
    install_requires=["numpy", "pandas", "scipy"],
    extras_require={"mcmc": ["emcee"]}
)
