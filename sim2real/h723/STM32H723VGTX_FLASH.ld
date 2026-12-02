ENTRY(Reset_Handler)

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 1024K
    AXI (rwx)   : ORIGIN = 0x24000000, LENGTH = 124K
    DMA (rw)    : ORIGIN = 0x2401F000, LENGTH = 4K
    DTCM (rw)   : ORIGIN = 0x20000000, LENGTH = 0x1EE00
    STACK (rw)  : ORIGIN = 0x2001EE00, LENGTH = 0x1200
}

_estack = ORIGIN(STACK) + LENGTH(STACK);

SECTIONS
{
    .isr_vector : { KEEP(*(.isr_vector)) } >FLASH
    .text :
    {
        *(.text .text.*)
        KEEP(*(.init))
        KEEP(*(.fini))
        . = ALIGN(4);
    } >FLASH
    .rodata : { *(.rodata .rodata.*) . = ALIGN(4); } >FLASH
    .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } >FLASH
    .ARM.exidx :
    {
        __exidx_start = .;
        *(.ARM.exidx* .gnu.linkonce.armexidx.*)
        __exidx_end = .;
    } >FLASH
    .preinit_array :
    {
        PROVIDE_HIDDEN(__preinit_array_start = .);
        KEEP(*(.preinit_array*))
        PROVIDE_HIDDEN(__preinit_array_end = .);
    } >FLASH
    .init_array :
    {
        PROVIDE_HIDDEN(__init_array_start = .);
        KEEP(*(SORT(.init_array.*)))
        KEEP(*(.init_array))
        PROVIDE_HIDDEN(__init_array_end = .);
    } >FLASH
    .fini_array :
    {
        PROVIDE_HIDDEN(__fini_array_start = .);
        KEEP(*(SORT(.fini_array.*)))
        KEEP(*(.fini_array))
        PROVIDE_HIDDEN(__fini_array_end = .);
    } >FLASH

    _sidata = LOADADDR(.data);
    .data :
    {
        . = ALIGN(4);
        _sdata = .;
        *(.data .data.*)
        . = ALIGN(4);
        _edata = .;
    } >AXI AT>FLASH
    .bss (NOLOAD) :
    {
        . = ALIGN(8);
        _sbss = .;
        *(.bss .bss.* COMMON)
        . = ALIGN(8);
        _ebss = .;
    } >AXI
    .libc_heap (NOLOAD) :
    {
        . = ALIGN(8);
        __heap_start__ = .;
        PROVIDE(end = .);
        . += 0x1000;
        __heap_end__ = .;
    } >AXI
    .dma_buffers (NOLOAD) :
    {
        . = ALIGN(32);
        __dma_start__ = .;
        *(.dma_buffers .dma_buffers.*)
        . = ALIGN(32);
        __dma_end__ = .;
    } >DMA
    .stack (NOLOAD) : { . += LENGTH(STACK); } >STACK
}
