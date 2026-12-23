from multiprocessing import freeze_support

if __name__ == "__main__":
    freeze_support()
    import sys
    if "--host" in sys.argv[1:]:
        from deeptrainer.host import main
        raise SystemExit(main(sys.argv[1:]))
    from deeptrainer.desktop import main
    raise SystemExit(main())
