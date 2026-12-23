if __name__ == "__main__":
    import sys
    if "--host" in sys.argv[1:]:
        from .host import main
        raise SystemExit(main(sys.argv[1:]))
    from .desktop import main
    raise SystemExit(main())
