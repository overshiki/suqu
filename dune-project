(lang dune 3.14)
(name suqu)
(generate_opam_files true)

(source
 (github znb888/suqu))

(authors "Naibin Zhou")

(maintainers "Naibin Zhou")

(license AGPL-3.0-or-later)

(package
 (name suqu)
 (synopsis "Superconducting qubit simulation compiler")
 (description
  "OCaml compiler that emits numerical instructions for a C++20 superconducting qubit simulation engine.")
 (depends
  ocaml
  dune
  (ounit2 :with-test)
  (yojson (>= 2.0))
  (odoc :with-doc)))
